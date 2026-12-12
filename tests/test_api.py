import json
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier

from backend import main
from backend.schemas import FEATURES


def test_verified_artifacts(api):
    model = api.app.state.model
    assert isinstance(model.forest, RandomForestClassifier)
    assert list(model.forest.feature_names_in_) == list(FEATURES)
    assert model.forest.classes_.tolist() == [0, 1]
    assert len(model.forest.estimators_) == model.forest.n_estimators == 100
    assert model.forest.class_weight == "balanced"
    assert model.forest.random_state == 42
    assert model.forest.max_depth is model.forest.max_features is None
    assert model.forest.min_samples_leaf == 1
    assert len(model.dataset) == 2500
    metrics, matrix = model.verify_holdout()
    assert metrics == pytest.approx(model.metadata["metrics_holdout"])
    assert matrix == [[436, 1], [0, 63]]


def test_health_info_and_swagger(api):
    request_id = str(uuid4())
    health = api.get("/health", headers={"X-Request-ID": request_id})
    assert health.status_code == 200
    assert health.headers["X-Request-ID"] == request_id
    assert health.json()["model_ready"] is True
    info = api.get("/model-info").json()
    assert info["model_version"] == health.json()["model_version"]
    assert info["features"] == list(FEATURES)
    assert info["metrics_holdout"]["accuracy"] == 0.998
    assert info["class_mapping"] == {"rain": 1, "no rain": 0}
    assert api.get("/docs").status_code == 200
    assert "/scenarios" in api.get("/openapi.json").json()["paths"]


def test_prediction_deterministic_and_ordered(api, weather):
    reordered = dict(reversed(list(weather.items())))
    result = api.post("/predict", json=reordered)
    assert result.status_code == 200, result.text
    result = result.json()
    assert result == api.post("/predict", json=weather).json()
    forest = api.app.state.model.forest
    frame = pd.DataFrame([weather], columns=list(FEATURES))
    by_class = dict(zip(forest.classes_, forest.predict_proba(frame)[0], strict=True))
    assert result["predicted_class"] == forest.predict(frame)[0]
    assert result["predicted_label"] in ("Rain", "No Rain")
    assert result["rain_probability"] == pytest.approx(by_class[1])
    assert result["no_rain_probability"] == pytest.approx(by_class[0])
    assert result["submitted_conditions"] == weather
    assert result["input_warnings"] == []


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("Temperature", True),
        ("Temperature", "20"),
        ("Temperature", None),
        ("Temperature", -275),
        ("Temperature", 1e40),
        ("Humidity", -1),
        ("Humidity", 101),
        ("Wind_Speed", -0.01),
        ("Cloud_Cover", 100.1),
        ("Cloud_Cover", -0.1),
        ("Pressure", 0),
        ("Pressure", 1200.01),
        ("Unknown", 4),
    ],
)
def test_invalid_inputs(api, weather, field, value):
    request_id = str(uuid4())
    response = api.post(
        "/predict", json={**weather, field: value}, headers={"X-Request-ID": request_id}
    )
    assert response.status_code == 422
    assert response.json()["error"]["details"][0]["field"] == f"body.{field}"
    assert response.json()["request_id"] == request_id


def test_reject_missing_malformed_nonfinite_and_oversized(api, weather):
    headers = {"Content-Type": "application/json"}
    assert api.post("/predict", json={"Temperature": 21}).status_code == 422
    assert api.post("/predict", content="", headers=headers).status_code == 422
    assert (
        api.post("/predict", content='{"Pressure":', headers=headers).status_code == 400
    )
    assert (
        api.post(
            "/predict", content="{}", headers={"Content-Type": "text/plain"}
        ).status_code
        == 415
    )
    assert api.post("/predict", content=" " * 8193, headers=headers).status_code == 413
    for value in (float("nan"), float("inf"), float("-inf")):
        response = api.post(
            "/predict",
            content=json.dumps({**weather, "Pressure": value}),
            headers=headers,
        )
        assert response.status_code == 422
        assert response.json()["error"]["details"][0]["field"] == "body.Pressure"


def test_boundaries_and_training_warnings(api, weather):
    conditions = {
        **weather,
        "Humidity": 0,
        "Cloud_Cover": 100,
        "Wind_Speed": 0,
        "Pressure": 1200,
    }
    response = api.post("/predict", json=conditions)
    assert response.status_code == 200
    assert response.json()["submitted_conditions"] == conditions
    warnings = response.json()["input_warnings"]
    assert {warning["feature"] for warning in warnings} == {
        "Humidity",
        "Cloud_Cover",
        "Wind_Speed",
        "Pressure",
    }
    assert warnings[0]["min"] == api.app.state.model.ranges["Humidity"]["min"]


def test_scenarios_and_comparison(api, weather):
    clear = {**weather, "Humidity": 35, "Cloud_Cover": 5}
    inputs = {"baseline": clear, "scenario_a": weather, "scenario_b": weather}
    response = api.post("/scenarios", json=inputs)
    assert response.status_code == 200
    scenarios = response.json()
    assert scenarios["scenario_a"] == scenarios["scenario_b"]
    assert scenarios["baseline"]["predicted_class"] == 0
    assert scenarios["scenario_a"]["predicted_class"] == 1
    result = api.post("/compare", json={"profile_a": clear, "profile_b": weather})
    assert result.status_code == 200
    assert result.json() == {
        "profile_a": scenarios["baseline"],
        "profile_b": scenarios["scenario_a"],
    }
    assert api.post("/scenarios", json={"baseline": clear}).status_code == 422
    assert (
        api.post("/compare", json={"profile_a": clear, "profile_b": {}}).status_code
        == 422
    )


def test_feature_importance_and_matrix(api):
    values = api.get("/feature-importance").json()
    assert sum(item["importance"] for item in values) == pytest.approx(1)
    assert [item["importance"] for item in values] == sorted(
        (item["importance"] for item in values), reverse=True
    )
    assert [item["feature"] for item in values[:3]] == [
        "Humidity",
        "Cloud_Cover",
        "Temperature",
    ]
    matrix = api.get("/confusion-matrix").json()
    diag = api.get("/model-diagnostics").json()
    assert matrix["labels"] == ["No Rain", "Rain"]
    assert matrix == diag["confusion_matrix"]
    assert (matrix["rows"], matrix["columns"]) == ("actual", "predicted")
    assert np.array(matrix["matrix"]).sum() == diag["test_rows"] == 500


def test_forest_is_fitted_and_supports_subtrees(api):
    response = api.get("/forest-insights", params={"tree": 7, "depth": 1})
    assert response.status_code == 200, response.text
    forest = response.json()
    assert (forest["tree_count"], forest["feature_count"]) == (100, 5)
    actual = api.app.state.model.forest.estimators_[7].tree_
    tree = forest["selected_tree"]
    assert tree["node_count"] == actual.node_count
    assert tree["root"]["feature"] == FEATURES[actual.feature[0]]
    assert tree["root"]["threshold"] == actual.threshold[0]
    child = tree["root"]["child_ids"][0]
    subtree = api.get(
        "/forest-insights", params={"tree": 7, "node": child, "depth": 0}
    ).json()["selected_tree"]
    assert subtree["root"]["id"] == child
    assert subtree["root_depth"] == 1
    assert not subtree["root"]["children"]
    assert api.get("/forest-insights?depth=10").status_code == 422
    assert api.get("/forest-insights?tree=100").status_code == 422
    assert api.get("/forest-insights?node=99999").status_code == 422


def test_startup_fails_with_artifact_diagnostics(monkeypatch):
    def broken():
        raise ValueError("Holdout metrics differ")

    monkeypatch.setattr(main, "RainModel", broken)
    with pytest.raises(
        RuntimeError, match="Holdout metrics differ.*backend/requirements"
    ):
        with TestClient(main.app):
            pass


def test_unexpected_error_is_sanitized(api, weather, monkeypatch):
    def broken(_):
        raise RuntimeError("private implementation details")

    monkeypatch.setattr(api.app.state.model, "predict", broken)
    response = api.post("/predict", json=weather)
    assert response.status_code == 500
    assert "implementation details" not in response.text
    assert response.json()["error"]["message"].startswith("RainSight could not")
    assert api.get("/missing").json()["error"]["message"] == "Not Found"
