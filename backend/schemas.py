from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


FEATURES = ("Temperature", "Humidity", "Wind_Speed", "Cloud_Cover", "Pressure")
CLASS_LABELS = {0: "No Rain", 1: "Rain"}
Finite = Annotated[float, Field(allow_inf_nan=False)]
StrictFinite = Annotated[float, Field(strict=True, allow_inf_nan=False)]
# scikit-learn trees convert inputs to float32 for inference.
FLOAT32_MAX = 3.4028234663852886e38
Feature = Literal["Temperature", "Humidity", "Wind_Speed", "Cloud_Cover", "Pressure"]
RainLabel = Literal["No Rain", "Rain"]
ClassKey = Literal["no rain", "rain"]
Parameters = dict[str, str | bool | int | float | None]


class WeatherProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    Temperature: Annotated[StrictFinite, Field(ge=-273.15, le=FLOAT32_MAX)]
    Humidity: Annotated[StrictFinite, Field(ge=0, le=100)]
    Wind_Speed: Annotated[StrictFinite, Field(ge=0, le=FLOAT32_MAX)]
    Cloud_Cover: Annotated[StrictFinite, Field(ge=0, le=100)]
    Pressure: Annotated[StrictFinite, Field(gt=0, le=1200)]


class ScenarioProfiles(BaseModel):
    model_config = ConfigDict(extra="forbid")

    baseline: WeatherProfile
    scenario_a: WeatherProfile
    scenario_b: WeatherProfile


class ComparisonProfiles(BaseModel):
    model_config = ConfigDict(extra="forbid")

    profile_a: WeatherProfile
    profile_b: WeatherProfile


class ObservedRange(BaseModel):
    min: float
    max: float


class RangeWarning(ObservedRange):
    feature: Feature
    submitted: float


class Prediction(BaseModel):
    predicted_class: Literal[0, 1]
    predicted_label: RainLabel
    rain_probability: float
    no_rain_probability: float
    submitted_conditions: WeatherProfile
    input_warnings: list[RangeWarning]
    model_version: str
    disclaimer: str


class ScenarioPredictions(BaseModel):
    baseline: Prediction
    scenario_a: Prediction
    scenario_b: Prediction


class ComparisonPredictions(BaseModel):
    profile_a: Prediction
    profile_b: Prediction


class AnalyticsFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rain: Literal["rain", "no rain"] | None = None
    temperature_min: Finite | None = None
    temperature_max: Finite | None = None
    humidity_min: Finite | None = None
    humidity_max: Finite | None = None
    wind_speed_min: Finite | None = None
    wind_speed_max: Finite | None = None
    cloud_cover_min: Finite | None = None
    cloud_cover_max: Finite | None = None
    pressure_min: Finite | None = None
    pressure_max: Finite | None = None

    @model_validator(mode="after")
    def check_bounds(self):
        for feature in FEATURES:
            lower, upper = self.bounds(feature)
            if lower is not None and upper is not None and lower > upper:
                raise ValueError(
                    f"{feature}: minimum must be less than or equal to maximum."
                )
        return self

    def bounds(self, feature):
        return tuple(
            getattr(self, f"{feature.lower()}_{edge}") for edge in ("min", "max")
        )


class Health(BaseModel):
    status: Literal["ready"]
    model_ready: Literal[True]
    model_version: str


class HoldoutMetrics(BaseModel):
    accuracy: float
    precision_rain: float
    recall_rain: float
    f1_rain: float
    roc_auc: float
    pr_auc_average_precision: float


class CrossValidation(BaseModel):
    folds: int
    scoring: str
    best_score: float


class ModelSplit(BaseModel):
    test_size: float
    stratified: bool
    random_state: int


class ModelInfo(BaseModel):
    project: str
    task: str
    algorithm: str
    model_version: str
    dataset_rows: int
    dataset_columns: list[str]
    features: list[Feature]
    target: str
    class_mapping: dict[ClassKey, int]
    target_counts: dict[ClassKey, int]
    train_rows: int
    test_rows: int
    split: ModelSplit
    cross_validation: CrossValidation
    best_params: Parameters
    model_parameters: Parameters
    feature_ranges: dict[Feature, ObservedRange]
    metrics_holdout: HoldoutMetrics
    versions: dict[str, str]
    evaluation_limitations: list[str]


class FeatureStatistics(ObservedRange):
    mean: float
    median: float
    p75: float


class Band(ObservedRange):
    includes_max: bool
    rain: int
    no_rain: int
    total: int
    rain_rate: float | None


class DatasetSummary(BaseModel):
    total_observations: int
    class_counts: dict[ClassKey, int]
    class_percentages: dict[ClassKey, float]
    feature_statistics: dict[Feature, FeatureStatistics]
    distributions: dict[Feature, list[Band]]


class Correlation(BaseModel):
    features: list[Feature]
    matrix: list[list[float | None]]


class AnalyticsResult(DatasetSummary):
    grouped_statistics: dict[ClassKey, dict[Feature, FeatureStatistics]]
    correlation: Correlation


class Importance(BaseModel):
    feature: Feature
    importance: float


class ConfusionMatrix(BaseModel):
    labels: list[RainLabel]
    class_order: list[Literal[0, 1]]
    matrix: list[list[int]]
    rows: Literal["actual"]
    columns: Literal["predicted"]


class Diagnostics(BaseModel):
    metrics_holdout: HoldoutMetrics
    confusion_matrix: ConfusionMatrix
    feature_importance: list[Importance]
    cross_validation: CrossValidation
    test_rows: int
    model_version: str


class TreeNode(BaseModel):
    id: int
    samples: int
    impurity: float
    class_distribution: dict[RainLabel, float]
    feature: Feature | None
    threshold: float | None
    child_ids: list[int]
    children: list["TreeNode"]


class Estimator(BaseModel):
    index: int
    depth: int
    root_depth: int
    node_count: int
    leaves: int
    root: TreeNode


class DepthStats(BaseModel):
    min: int
    mean: float
    max: int


class Forest(BaseModel):
    tree_count: int
    feature_count: int
    best_params: Parameters
    depth: DepthStats
    total_leaves: int
    total_nodes: int
    selected_tree: Estimator


class ErrorDetail(BaseModel):
    field: str
    message: str


class ErrorMessage(BaseModel):
    message: str
    details: list[ErrorDetail]


class ApiErrorResponse(BaseModel):
    error: ErrorMessage
    request_id: str
