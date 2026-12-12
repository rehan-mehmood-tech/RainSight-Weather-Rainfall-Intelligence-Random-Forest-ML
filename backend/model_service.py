import hashlib
import io
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from .schemas import CLASS_LABELS, FEATURES, Prediction, RangeWarning, WeatherProfile

ROOT = Path(__file__).resolve().parents[1]
MATRIX_KEY = "confusion_matrix_rows_actual_cols_predicted_order_0_no_rain_1_rain"
PROJECT = "RainSight — Weather & Rainfall Intelligence"
DISCLAIMER = (
    "The model estimates class probabilities for submitted conditions. These estimates "
    "are uncalibrated and intended for education. Use operational weather sources for decisions."
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


class RainModel:
    def __init__(self):
        self.metadata = json.loads(
            (ROOT / "model_metadata.json").read_text(encoding="utf-8")
        )
        self.dataset = pd.read_csv(ROOT / "weather_forecast_data.csv")
        self._verify_dataset()

        artifact = (ROOT / "atmosiq_random_forest.joblib").read_bytes()
        self.version = hashlib.sha256(artifact).hexdigest()[:16]
        # Only deserialize the original repository artifact.
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            self.forest = joblib.load(io.BytesIO(artifact))
        self.parameters = (
            self.forest.get_params()
            if isinstance(self.forest, RandomForestClassifier)
            else {}
        )
        self._verify_model()
        self.metrics, self.matrix = self.verify_holdout()

    def _verify_dataset(self):
        metadata, dataset = self.metadata, self.dataset
        columns = [*FEATURES, "Rain"]
        require(
            list(dataset.columns) == metadata["dataset_columns"] == columns,
            "Check CSV column names and order.",
        )
        require(
            metadata["features"] == list(FEATURES) and metadata["target"] == "Rain",
            "Check metadata feature and target names.",
        )
        require(
            len(dataset) == metadata["dataset_rows"] == 2500, "Check CSV row count."
        )
        dataset[list(FEATURES)] = dataset[list(FEATURES)].apply(
            pd.to_numeric, errors="raise"
        )
        dataset["Rain"] = dataset["Rain"].astype(str).str.strip().str.lower()
        require(
            np.isfinite(dataset[list(FEATURES)].to_numpy()).all(),
            "CSV contains nonfinite features.",
        )
        require(not dataset.duplicated().any(), "CSV contains duplicate records.")
        require(
            dataset["Rain"].value_counts().to_dict() == metadata["target_counts"],
            "Check CSV class counts.",
        )
        require(
            metadata["class_mapping"] == {"no rain": 0, "rain": 1},
            "Check metadata class mapping.",
        )
        require(
            set(dataset["Rain"]) == set(metadata["class_mapping"]),
            "Check CSV class labels.",
        )
        for name in FEATURES:
            observed = self.ranges[name]
            require(
                np.allclose(
                    [dataset[name].min(), dataset[name].max()],
                    [observed["min"], observed["max"]],
                    rtol=1e-12,
                    atol=1e-12,
                ),
                f"Check observed range for {name}.",
            )

    @property
    def ranges(self):
        return self.metadata["feature_ranges_observed"]

    def _verify_model(self):
        forest = self.forest
        require(
            isinstance(forest, RandomForestClassifier),
            "Expected a fitted RandomForestClassifier artifact.",
        )
        require(
            list(forest.feature_names_in_) == list(FEATURES)
            and forest.n_features_in_ == len(FEATURES),
            "Saved model feature contract differs.",
        )
        require(
            list(forest.classes_) == list(CLASS_LABELS),
            "Saved model class order differs.",
        )
        require(
            len(forest.estimators_)
            == forest.n_estimators
            == self.metadata["best_params"]["n_estimators"],
            "Saved model tree count differs.",
        )
        require(
            all(
                self.parameters.get(key) == value
                for key, value in self.metadata["best_params"].items()
            ),
            "Saved model hyperparameters differ.",
        )
        require(
            self.parameters["random_state"] == self.metadata["split"]["random_state"],
            "Saved model seed differs.",
        )
        actual = forest.feature_importances_
        expected = [
            self.metadata["feature_importance_impurity"][key] for key in FEATURES
        ]
        require(
            np.allclose(actual, expected, atol=1e-12, rtol=1e-9)
            and np.isclose(sum(actual), 1),
            "Saved model feature importances differ.",
        )

    def verify_holdout(self):
        split = self.metadata["split"]
        require(
            split == {"test_size": 0.2, "stratified": True, "random_state": 42},
            "Split differs from the notebook's 80/20 stratified split with seed 42.",
        )
        y = self.dataset["Rain"].map(self.metadata["class_mapping"]).astype(int)
        train, test, _, actual = train_test_split(
            self.dataset[list(FEATURES)],
            y,
            test_size=split["test_size"],
            random_state=split["random_state"],
            stratify=y,
        )
        require(
            len(train) == self.metadata["train_rows"]
            and len(test) == self.metadata["test_rows"],
            "Check holdout and training sizes.",
        )
        predicted = self.forest.predict(test)
        probabilities = self.forest.predict_proba(test)
        require(
            probabilities.shape == (len(test), len(CLASS_LABELS))
            and np.isfinite(probabilities).all()
            and ((probabilities >= 0) & (probabilities <= 1)).all()
            and np.allclose(probabilities.sum(axis=1), 1),
            "Saved model returned invalid holdout probabilities.",
        )
        rain = probabilities[:, list(self.forest.classes_).index(1)]
        metrics = {
            "accuracy": accuracy_score(actual, predicted),
            "precision_rain": precision_score(actual, predicted, zero_division=0),
            "recall_rain": recall_score(actual, predicted, zero_division=0),
            "f1_rain": f1_score(actual, predicted, zero_division=0),
            "roc_auc": roc_auc_score(actual, rain),
            "pr_auc_average_precision": average_precision_score(actual, rain),
        }
        for key, value in metrics.items():
            expected = self.metadata["metrics_holdout"][key]
            require(
                np.isclose(value, expected, atol=1e-10, rtol=1e-9),
                f"Holdout {key} differs: expected {expected}, got {value}. Restore the matching CSV, metadata, and model.",
            )
        matrix = confusion_matrix(actual, predicted, labels=list(CLASS_LABELS)).tolist()
        require(
            matrix == self.metadata[MATRIX_KEY],
            f"Holdout confusion matrix differs: got {matrix}.",
        )
        return {key: float(value) for key, value in metrics.items()}, matrix

    def predict(self, profiles: dict[str, WeatherProfile]) -> dict[str, Prediction]:
        frame = pd.DataFrame(
            [profile.model_dump() for profile in profiles.values()],
            columns=list(FEATURES),
        )
        labels = self.forest.predict(frame)
        probabilities = self.forest.predict_proba(frame)
        result = {}
        for (key, profile), label, row in zip(
            profiles.items(), labels, probabilities, strict=True
        ):
            by_class = dict(zip(self.forest.classes_, row, strict=True))
            input_warnings = [
                RangeWarning(feature=feature, submitted=value, **self.ranges[feature])
                for feature, value in profile.model_dump().items()
                if not self.ranges[feature]["min"]
                <= value
                <= self.ranges[feature]["max"]
            ]
            result[key] = Prediction(
                predicted_class=int(label),
                predicted_label=CLASS_LABELS[label],
                rain_probability=by_class[1],
                no_rain_probability=by_class[0],
                submitted_conditions=profile,
                input_warnings=input_warnings,
                model_version=self.version,
                disclaimer=DISCLAIMER,
            )
        return result

    def feature_importance(self):
        importance = zip(FEATURES, self.forest.feature_importances_, strict=True)
        return [
            {"feature": name, "importance": float(value)}
            for name, value in sorted(importance, key=lambda pair: -pair[1])
        ]

    def confusion_matrix(self):
        return {
            "labels": list(CLASS_LABELS.values()),
            "class_order": list(CLASS_LABELS),
            "matrix": self.matrix,
            "rows": "actual",
            "columns": "predicted",
        }

    def info(self):
        keys = (
            "task",
            "dataset_rows",
            "dataset_columns",
            "features",
            "target",
            "class_mapping",
            "target_counts",
            "train_rows",
            "test_rows",
            "split",
            "cross_validation",
            "best_params",
            "versions",
        )
        return {
            **{key: self.metadata[key] for key in keys},
            "project": PROJECT,
            "algorithm": type(self.forest).__name__,
            "model_version": self.version,
            "feature_ranges": self.ranges,
            "model_parameters": self.parameters,
            "metrics_holdout": self.metrics,
            "evaluation_limitations": [*self.metadata["notes"], DISCLAIMER],
        }

    def tree(self, index, root, depth):
        tree = self.forest.estimators_[index].tree_

        def node(node_id, remaining):
            left, right = (
                int(tree.children_left[node_id]),
                int(tree.children_right[node_id]),
            )
            leaf = left == right
            children = [] if leaf else [left, right]
            return {
                "id": node_id,
                "samples": int(tree.n_node_samples[node_id]),
                "impurity": float(tree.impurity[node_id]),
                "class_distribution": dict(
                    zip(
                        CLASS_LABELS.values(),
                        tree.value[node_id, 0].tolist(),
                        strict=True,
                    )
                ),
                "feature": None if leaf else FEATURES[tree.feature[node_id]],
                "threshold": None if leaf else float(tree.threshold[node_id]),
                "child_ids": children,
                "children": [node(child, remaining - 1) for child in children]
                if remaining
                else [],
            }

        if not 0 <= root < tree.node_count:
            raise IndexError("This node is outside the selected tree.")
        depths = [int(estimator.get_depth()) for estimator in self.forest.estimators_]
        leaves = [
            int(estimator.get_n_leaves()) for estimator in self.forest.estimators_
        ]
        return {
            "tree_count": len(depths),
            "feature_count": len(FEATURES),
            "best_params": self.metadata["best_params"],
            "depth": {
                "min": min(depths),
                "mean": float(np.mean(depths)),
                "max": max(depths),
            },
            "total_leaves": sum(leaves),
            "total_nodes": sum(
                estimator.tree_.node_count for estimator in self.forest.estimators_
            ),
            "selected_tree": {
                "index": index,
                "depth": depths[index],
                "leaves": leaves[index],
                "node_count": int(tree.node_count),
                "root_depth": int(tree.compute_node_depths()[root]) - 1,
                "root": node(root, depth),
            },
        }


if __name__ == "__main__":
    model = RainModel()
    print(
        json.dumps(
            {
                "model_version": model.version,
                "metrics": model.metrics,
                **model.confusion_matrix(),
            },
            indent=2,
        )
    )
