from functools import lru_cache

import numpy as np
import pandas as pd

from .schemas import FEATURES, AnalyticsFilters

BANDS = {
    "Temperature": np.arange(10, 36, 5),
    "Humidity": np.arange(30, 101, 10),
    "Wind_Speed": np.arange(0, 21, 4),
    "Cloud_Cover": np.arange(0, 101, 20),
    "Pressure": np.arange(980, 1051, 10),
}
CLASSES = ("no rain", "rain")


def feature_statistics(frame):
    if frame.empty:
        return {}
    numeric = frame[list(FEATURES)]
    return {
        feature: {
            "min": float(series.min()),
            "max": float(series.max()),
            "mean": float(series.mean()),
            "median": float(series.median()),
            "p75": float(series.quantile(0.75)),
        }
        for feature, series in numeric.items()
    }


def distribution(data, feature, edges):
    result = []
    for index, (lower, upper) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        last = index == len(edges) - 2
        values = data[feature]
        inside = (values >= lower) & ((values <= upper) if last else (values < upper))
        counts = data.loc[inside, "Rain"].value_counts()
        rain, clear = int(counts.get("rain", 0)), int(counts.get("no rain", 0))
        total = rain + clear
        result.append(
            {
                "min": float(lower),
                "max": float(upper),
                "includes_max": last,
                "rain": rain,
                "no_rain": clear,
                "total": total,
                "rain_rate": 100 * rain / total if total else None,
            }
        )
    return result


class Analytics:
    def __init__(self, dataset):
        self.dataset = dataset
        self.edges = {
            feature: np.union1d(
                edges,
                [
                    min(edges[0], dataset[feature].min()),
                    max(edges[-1], dataset[feature].max()),
                ],
            )
            for feature, edges in BANDS.items()
        }
        self.unfiltered = self._compute(AnalyticsFilters())
        self.filtered = lru_cache(maxsize=64)(self._compute_json)

    def summary(self):
        keys = (
            "total_observations",
            "class_counts",
            "class_percentages",
            "feature_statistics",
            "distributions",
        )
        return {key: self.unfiltered[key] for key in keys}

    def query(self, filters):
        if not filters.model_dump(exclude_none=True):
            return self.unfiltered
        return self.filtered(filters.model_dump_json())

    def _compute_json(self, key):
        return self._compute(AnalyticsFilters.model_validate_json(key))

    def _compute(self, filters):
        frame = self.dataset
        mask = pd.Series(True, index=frame.index)
        if filters.rain is not None:
            mask &= frame["Rain"] == filters.rain
        for feature in FEATURES:
            lower, upper = filters.bounds(feature)
            if lower is not None:
                mask &= frame[feature] >= lower
            if upper is not None:
                mask &= frame[feature] <= upper
        frame = frame.loc[mask]
        total = len(frame)
        counts = {key: int(frame["Rain"].eq(key).sum()) for key in CLASSES}
        correlations = frame[list(FEATURES)].corr()
        return {
            "total_observations": total,
            "class_counts": counts,
            "class_percentages": {
                key: 100 * count / total if total else 0.0
                for key, count in counts.items()
            },
            "feature_statistics": feature_statistics(frame),
            "distributions": {
                key: distribution(frame, key, edges) if total else []
                for key, edges in self.edges.items()
            },
            "grouped_statistics": {
                key: feature_statistics(frame.loc[frame["Rain"] == key])
                for key in CLASSES
            },
            "correlation": {
                "features": list(FEATURES),
                "matrix": [
                    [float(value) if np.isfinite(value) else None for value in row]
                    for row in correlations.to_numpy()
                ],
            },
        }
