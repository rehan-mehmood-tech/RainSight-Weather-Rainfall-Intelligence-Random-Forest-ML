import pytest

from backend.schemas import FEATURES


def test_dataset_summary_uses_csv(api):
    response = api.get("/dataset-summary")
    assert response.status_code == 200
    data = response.json()
    assert data["total_observations"] == 2500
    assert data["class_counts"] == {"rain": 314, "no rain": 2186}
    assert data["class_percentages"]["rain"] == pytest.approx(12.56)
    assert data["feature_statistics"]["Humidity"]["mean"] == pytest.approx(
        api.app.state.model.dataset["Humidity"].mean()
    )
    for name in FEATURES:
        assert sum(band["total"] for band in data["distributions"][name]) == 2500
        assert sum(band["rain"] for band in data["distributions"][name]) == 314


def test_filters_intersect_and_charts_use_same_observations(api):
    filters = {
        "rain": "rain",
        "temperature_max": 25,
        "humidity_min": 88,
        "wind_speed_min": 5,
        "cloud_cover_min": 80,
        "pressure_max": 1020,
    }
    response = api.get("/analytics", params=filters)
    assert response.status_code == 200, response.text
    data = response.json()
    expected = api.app.state.model.dataset.query(
        "Rain == 'rain' and Temperature <= 25 and Humidity >= 88 and Wind_Speed >= 5 and Cloud_Cover >= 80 and Pressure <= 1020"
    )
    assert 0 < len(expected) < 314
    assert data["total_observations"] == len(expected)
    assert data["class_counts"] == {"rain": len(expected), "no rain": 0}
    assert data["class_percentages"]["rain"] == 100
    assert data["grouped_statistics"]["no rain"] == {}
    assert data["feature_statistics"]["Humidity"]["median"] == pytest.approx(
        expected["Humidity"].median()
    )
    assert data["correlation"]["matrix"][0][1] == pytest.approx(
        expected["Temperature"].corr(expected["Humidity"])
    )
    for name in FEATURES:
        assert sum(band["total"] for band in data["distributions"][name]) == len(
            expected
        )
        for band in data["distributions"][name]:
            assert band["rain_rate"] == (100 if band["total"] else None)


def test_empty_and_single_record_filters(api):
    empty = api.get("/analytics?pressure_min=1100").json()
    assert empty["total_observations"] == 0
    assert empty["class_counts"] == {"no rain": 0, "rain": 0}
    assert empty["feature_statistics"] == {}
    assert all(not bands for bands in empty["distributions"].values())
    assert all(value is None for row in empty["correlation"]["matrix"] for value in row)
    value = api.app.state.model.dataset["Humidity"].iloc[0]
    one = api.get(
        "/analytics", params={"humidity_min": value, "humidity_max": value}
    ).json()
    assert one["total_observations"] == 1
    assert one["correlation"]["matrix"][0][0] is None


@pytest.mark.parametrize(
    "query",
    [
        "humidity_min=90&humidity_max=70",
        "rain=maybe",
        "temperature_min=inf",
        "season=winter",
    ],
)
def test_invalid_filters(api, query):
    assert api.get(f"/analytics?{query}").status_code == 422
