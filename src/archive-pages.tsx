import { useState } from "react";
import {
  features,
  useRead,
  useWrite,
  type Analytics as AnalyticsData,
  type Band,
  type DatasetSummary,
  type Diagnostics,
  type Feature,
  type Importance,
  type Load,
  type ModelInfo,
  type Prediction,
  type Query,
  type Stats,
  type TreeNode,
} from "./api";
import {
  Alert,
  Empty,
  Icon,
  Loading,
  Metric,
  PageHeader,
  Panel,
  count,
  featureLabel,
  format,
  percent,
} from "./ui";
import { example, inputs, WeatherGauges } from "./weather-pages";

function ReadState({ busy, error, retry }: Load<unknown> & { retry: () => void }) {
  if (error) return <Alert retry={retry}>{error}</Alert>;
  return busy ? <Loading /> : null;
}

const ratio = (value: number) => `${value.toFixed(2)}%`;
function classLegend() {
  return (
    <div className="legend">
      <i className="legend-navy" /> No Rain <i className="legend-red" /> Rain
    </div>
  );
}
const bandLabel = (bin: Band) => `${format(bin.min)}–${format(bin.max)}`;
function binDetail(bin: Band, unit: string) {
  const bounds = `${format(bin.min)} to ${bin.includes_max ? "" : "under "}${format(bin.max)} ${unit}`;
  return `${bounds} · ${count(bin.no_rain)} No Rain · ${count(bin.rain)} Rain${bin.rain_rate === null ? "" : ` · ${ratio(bin.rain_rate)} Rain`}`;
}

function BinnedChart({ bands, feature }: { bands: Band[]; feature: Feature }) {
  const max = Math.max(...bands.map((bin) => bin.total), 1);
  const unit = inputs[feature].unit;
  return (
    <>
      {classLegend()}
      <div
        className="bar-chart stacked-chart"
        role="group"
        aria-label={`${featureLabel(feature)} observations by band`}
      >
        {bands.map((bin, index) => (
          <div
            className="bar-col"
            key={bin.min}
            tabIndex={0}
            aria-label={binDetail(bin, unit)}
            data-tooltip={binDetail(bin, unit)}
          >
            <span className="bar-value">{bin.total || ""}</span>
            <div
              className="bar bar--rain"
              style={{ height: `${(bin.rain / max) * 88}%`, animationDelay: `${index * 45}ms` }}
            />
            <div
              className="bar"
              style={{ height: `${(bin.no_rain / max) * 88}%`, animationDelay: `${index * 45}ms` }}
            />
            <small>{bandLabel(bin)}</small>
          </div>
        ))}
      </div>
      <p className="caption chart-caption">
        Observations by {featureLabel(feature).toLowerCase()} band ({unit})
      </p>
    </>
  );
}

function FeatureBars({ data, full = false }: { data: Importance[]; full?: boolean }) {
  return (
    <div className={`feature-bars ${full ? "feature-bars--full" : ""}`}>
      {data.map(({ feature, importance }, index) => (
        <div className="feature-row" key={feature}>
          <span className="feature-rank">0{index + 1}</span>
          <span>{featureLabel(feature)}</span>
          <div className="feature-track">
            <i style={{ width: percent(importance), animationDelay: `${index * 80}ms` }} />
          </div>
          <strong title={String(importance)}>{percent(importance)}</strong>
        </div>
      ))}
      {full && (
        <p className="caption">
          Impurity importance measures each feature’s contribution to fitted splits. It does not
          establish causation.
        </p>
      )}
    </div>
  );
}

function Donut({ data }: { data: DatasetSummary }) {
  const rain = data.class_percentages.rain;
  return (
    <div className="donut-wrap">
      <div
        className="donut"
        role="img"
        aria-label={`${ratio(rain)} Rain, ${ratio(data.class_percentages["no rain"])} No Rain`}
        style={{
          background: `conic-gradient(var(--oxblood) 0 ${rain}%, var(--navy) ${rain}% 100%)`,
        }}
      >
        <div>
          <b>{count(data.total_observations)}</b>
          <span>observations</span>
        </div>
      </div>
      <div className="donut-legend">
        <span>
          <i className="legend-navy" />
          <b>{ratio(data.class_percentages["no rain"])}</b>No Rain
        </span>
        <span>
          <i className="legend-red" />
          <b>{ratio(rain)}</b>Rain
        </span>
      </div>
    </div>
  );
}

type ModelResource = Load<ModelInfo> & { retry: () => void };
export function Dashboard({
  go,
  model,
  result,
  onResult,
  enabled,
}: {
  go: (page: "predictor" | "intelligence") => void;
  model: ModelResource;
  result?: Prediction;
  onResult: (data: Prediction) => void;
  enabled: boolean;
}) {
  const summary = useRead("datasetSummary", undefined, enabled);
  const diagnostics = useRead("diagnostics", undefined, enabled);
  const prediction = useWrite("predict");
  const data = summary.data;
  const weather = result?.submitted_conditions ?? example;
  const metrics = model.data?.metrics_holdout;
  function submit() {
    void prediction.run(example, onResult);
  }
  return (
    <div className="page-enter">
      <PageHeader
        kicker="Station overview"
        title="Weather Operations Dashboard"
        description="Explore recorded weather conditions and Random Forest classifications for submitted profiles."
        action={
          <button className="button button--primary" onClick={() => go("predictor")}>
            Open Predictor <Icon name="arrow" />
          </button>
        }
      />
      <div className="metrics-grid">
        <Metric
          value={data ? count(data.total_observations) : "—"}
          label="Total observations"
          sub="Dataset records"
        />
        <Metric
          value={data ? count(data.class_counts["no rain"]) : "—"}
          label="No Rain"
          sub={data && `${ratio(data.class_percentages["no rain"])} of dataset`}
          tone="blue"
        />
        <Metric
          value={data ? count(data.class_counts.rain) : "—"}
          label="Rain"
          sub={data && `${ratio(data.class_percentages.rain)} of dataset`}
          tone="red"
        />
        <Metric
          value={metrics ? percent(metrics.accuracy) : "—"}
          label="Accuracy"
          sub="Verified holdout"
          tone="green"
        />
      </div>
      {summary.error && <ReadState {...summary} />}
      <div className="dashboard-grid">
        <Panel className="prediction-card">
          <span className="eyebrow">Prediction console / PRD</span>
          <div className="prediction-weather">
            <svg viewBox="0 0 72 54" aria-hidden="true">
              <path
                d="M21 35a12 12 0 0 1 3-23 16 16 0 0 1 30 7 9 9 0 0 1-1 18H21Z"
                fill="none"
                stroke="currentColor"
                strokeWidth="2.4"
              />
              {result?.predicted_class === 1 && (
                <path
                  d="m26 43-3 6m14-6-3 6m14-6-3 6"
                  stroke="currentColor"
                  strokeWidth="2.4"
                  strokeLinecap="round"
                />
              )}
            </svg>
            <div>
              <span>{result ? "Last submitted profile" : "Prediction"}</span>
              <strong aria-live="polite">{result?.predicted_label ?? "Awaiting input"}</strong>
            </div>
          </div>
          {result && (
            <div className="probability">
              <div>
                <span>Rain class estimate</span>
                <b>{percent(result.rain_probability)}</b>
              </div>
              <div className="probability-track">
                <i style={{ width: percent(result.rain_probability) }} />
              </div>
            </div>
          )}
          <p>
            {result
              ? "Model estimate for the conditions shown on the instruments."
              : "Submit the example profile shown on the instruments, or enter your own conditions."}
          </p>
          {prediction.error && <Alert>{prediction.error}</Alert>}
          <button type="button" className="text-button" disabled={prediction.busy} onClick={submit}>
            {prediction.busy
              ? "Waiting for model service…"
              : prediction.error
                ? "Retry example prediction"
                : "Run example prediction"}{" "}
            <Icon name="arrow" />
          </button>
        </Panel>
        <Panel
          title="Instrument Conditions"
          code={result ? "Last submitted profile" : "Example conditions"}
          className="gauges-panel"
        >
          <WeatherGauges weather={weather} />
          <div className="micro-stats">
            <div>
              <span>Wind</span>
              <strong>
                {format(weather.Wind_Speed)} <small>km/h</small>
              </strong>
            </div>
            <div>
              <span>Cloud cover</span>
              <strong>
                {format(weather.Cloud_Cover)} <small>%</small>
              </strong>
            </div>
            <div>
              <span>Dataset range</span>
              <strong>
                {result
                  ? result.input_warnings.length
                    ? `${result.input_warnings.length} outside`
                    : "Within bounds"
                  : "Example"}
              </strong>
            </div>
          </div>
        </Panel>
        <Panel title="Model Reference" code="Holdout evaluation" className="model-ref">
          {metrics ? (
            <>
              {(
                [
                  ["Precision", metrics.precision_rain],
                  ["Recall", metrics.recall_rain],
                  ["F1-score", metrics.f1_rain],
                  ["ROC-AUC", metrics.roc_auc],
                ] as const
              ).map(([name, value]) => (
                <div className="ref-row" key={name}>
                  <span>{name}</span>
                  <strong>{value.toFixed(4)}</strong>
                </div>
              ))}
              <div className="note note--compact">
                Results describe {count(model.data!.test_rows)} held-out rows from the educational
                dataset.
              </div>
            </>
          ) : (
            <ReadState {...model} />
          )}
        </Panel>
        <Panel title="Humidity vs Rain" code="Binned observations" className="chart-panel">
          {data ? (
            <BinnedChart bands={data.distributions.Humidity} feature="Humidity" />
          ) : (
            <ReadState {...summary} />
          )}
        </Panel>
        <Panel title="Feature Importance" code="Random Forest" className="importance-panel">
          {diagnostics.data ? (
            <FeatureBars data={diagnostics.data.feature_importance} />
          ) : (
            <ReadState {...diagnostics} />
          )}
        </Panel>
        <Panel title="Class Distribution" code="Target balance" className="interpretation-panel">
          {data && <Donut data={data} />}
          <button className="collapse-button" onClick={() => go("intelligence")}>
            Review model intelligence <Icon name="arrow" />
          </button>
        </Panel>
        {data && (
          <Panel
            title="Dataset Weather Statistics"
            code="All observations"
            className="dashboard-stats"
          >
            <StatisticsTable stats={data.feature_statistics} />
          </Panel>
        )}
      </div>
    </div>
  );
}

function StatisticsTable({ stats }: { stats: Partial<Record<Feature, Stats>> }) {
  return (
    <div className="table-scroll">
      <table className="data-table">
        <thead>
          <tr>
            <th scope="col">Feature</th>
            <th scope="col">Min</th>
            <th scope="col">Mean</th>
            <th scope="col">Median</th>
            <th scope="col">P75</th>
            <th scope="col">Max</th>
          </tr>
        </thead>
        <tbody>
          {features.map((feature) => {
            const value = stats[feature];
            return (
              value && (
                <tr key={feature}>
                  <th scope="row">
                    {featureLabel(feature)} ({inputs[feature].unit})
                  </th>
                  {(["min", "mean", "median", "p75", "max"] as const).map((key) => (
                    <td key={key}>{format(value[key])}</td>
                  ))}
                </tr>
              )
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

const analyticsEdges = ["min", "max"] as const;
const filterKey = (feature: Feature, edge: string) => `${feature.toLowerCase()}_${edge}`;
function exportAnalytics(data: AnalyticsData) {
  const lines = ["Feature,Unit,Minimum,Maximum,Includes maximum,No Rain,Rain,Total,Rain rate (%)"];
  for (const feature of features) {
    for (const band of data.distributions[feature]) {
      lines.push(
        [
          feature,
          inputs[feature].unit,
          band.min,
          band.max,
          band.includes_max,
          band.no_rain,
          band.rain,
          band.total,
          band.rain_rate ?? "",
        ].join(","),
      );
    }
  }
  const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8" }));
  const download = document.createElement("a");
  download.href = url;
  download.download = "rainsight-analytics.csv";
  download.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function Analytics({ enabled }: { enabled: boolean }) {
  const [draft, setDraft] = useState<Record<string, string>>({});
  const [filters, setFilters] = useState<Query>({});
  const [filterError, setFilterError] = useState("");
  const [expanded, setExpanded] = useState(false);
  const response = useRead("analytics", filters, enabled);
  const data = response.data;
  function apply() {
    const query: Query = {};
    for (const [key, value] of Object.entries(draft)) {
      if (value === "") continue;
      if (key === "rain") query[key] = value;
      else if (Number.isFinite(Number(value))) query[key] = Number(value);
      else {
        setFilterError("Use finite numbers for filter bounds.");
        return;
      }
    }
    for (const feature of features) {
      const min = query[filterKey(feature, "min")];
      const max = query[filterKey(feature, "max")];
      if (typeof min === "number" && typeof max === "number" && min > max) {
        setFilterError(`${featureLabel(feature)} minimum must be at or below the maximum.`);
        return;
      }
    }
    setFilterError("");
    setFilters(query);
  }
  return (
    <div className="page-enter">
      <PageHeader
        kicker="Historical archive"
        title="Weather Analytics"
        description="Explore distributions and relationships in the original weather observations."
        action={
          <button
            className="button button--secondary"
            disabled={!data?.total_observations}
            onClick={() => data && exportAnalytics(data)}
          >
            <Icon name="download" /> Export view
          </button>
        }
      />
      <Panel className="filter-panel">
        <form
          className="analytics-filters"
          onSubmit={(event) => {
            event.preventDefault();
            apply();
          }}
          noValidate
        >
          <div className="filter-group">
            <label>
              <span>Rain status</span>
              <select
                aria-label="Rain status"
                value={draft.rain ?? ""}
                onChange={(event) => setDraft({ ...draft, rain: event.target.value })}
              >
                <option value="">All observations</option>
                <option value="rain">Rain only</option>
                <option value="no rain">No Rain only</option>
              </select>
            </label>
            {features.map((feature) => (
              <fieldset className="range-filter" key={feature}>
                <legend>
                  {featureLabel(feature)} ({inputs[feature].unit})
                </legend>
                {analyticsEdges.map((edge) => {
                  const key = filterKey(feature, edge);
                  return (
                    <input
                      type="number"
                      step="any"
                      key={key}
                      aria-label={`${featureLabel(feature)} ${edge}`}
                      placeholder={edge === "min" ? "Min" : "Max"}
                      value={draft[key] ?? ""}
                      onChange={(event) => setDraft({ ...draft, [key]: event.target.value })}
                    />
                  );
                })}
              </fieldset>
            ))}
          </div>
          {filterError && <Alert>{filterError}</Alert>}
          <div className="filter-actions">
            <button className="button button--primary">Apply Filters</button>
            <button
              type="button"
              className="button button--secondary"
              onClick={() => {
                setDraft({});
                setFilters({});
                setFilterError("");
              }}
            >
              <Icon name="reset" /> Reset filters
            </button>
            <span className="filter-count" role="status">
              {data ? (
                <>
                  Showing <b>{count(data.total_observations)}</b> observations
                </>
              ) : response.busy ? (
                "Updating observations…"
              ) : (
                ""
              )}
            </span>
          </div>
        </form>
      </Panel>
      <ReadState {...response} />
      {data &&
        (data.total_observations ? (
          <AnalyticsCharts data={data} />
        ) : (
          <Panel>
            <Empty title="No matching observations">
              Change or reset your filters to see the weather observations.
            </Empty>
          </Panel>
        ))}
      <button
        className="collapse-button"
        aria-expanded={expanded}
        onClick={() => setExpanded(!expanded)}
      >
        {expanded ? "Hide" : "Show"} methodology & data notes <span>{expanded ? "−" : "+"}</span>
      </button>
      {expanded && (
        <div className="method-note">
          The CSV contains condition profiles without dates or locations. All filters intersect and
          include their minimum and maximum. Chart bands include their lower bound and exclude their
          upper bound up to the final band, which includes both. Rain occurrence divides Rain
          observations by all observations in each band.
        </div>
      )}
    </div>
  );
}

function AnalyticsCharts({ data }: { data: AnalyticsData }) {
  const wind = data.feature_statistics.Wind_Speed!;
  return (
    <div className="analytics-grid">
      <Panel title="Humidity vs Rain" code="Observation count" className="analytics-main">
        <BinnedChart bands={data.distributions.Humidity} feature="Humidity" />
      </Panel>
      <Panel title="Class Distribution" code="Filtered observations">
        <Donut data={data} />
        <p className="caption">
          {count(data.class_counts.rain)} Rain observations · {count(data.class_counts["no rain"])}{" "}
          No Rain observations
        </p>
      </Panel>
      <Panel title="Temperature Distribution" code="Counts by class">
        <BinnedChart bands={data.distributions.Temperature} feature="Temperature" />
      </Panel>
      <Panel title="Pressure Distribution" code="Counts by hPa band">
        <PressureChart bands={data.distributions.Pressure} />
      </Panel>
      <Panel
        title="Cloud Cover Pattern"
        code="Rain occurrence by cloud cover"
        className="wide-panel"
      >
        <div className="horizontal-bars">
          {data.distributions.Cloud_Cover.map((bin) => (
            <div
              key={bin.min}
              tabIndex={0}
              title={binDetail(bin, "%")}
              aria-label={binDetail(bin, "%")}
            >
              <span>{bandLabel(bin)}%</span>
              <i>
                <b style={{ width: `${bin.rain_rate ?? 0}%` }} />
              </i>
              <strong>{bin.rain_rate === null ? "—" : ratio(bin.rain_rate)}</strong>
            </div>
          ))}
        </div>
      </Panel>
      <Panel title="Wind Overview" code="Counts by speed band">
        <div className="wind-card">
          <strong>{format(wind.median)}</strong>
          <span>km/h median</span>
        </div>
        <BinnedChart bands={data.distributions.Wind_Speed} feature="Wind_Speed" />
        <div className="three-stats">
          <span>
            <b>{format(wind.min)}</b> Min
          </span>
          <span>
            <b>{format(wind.p75)}</b> P75
          </span>
          <span>
            <b>{format(wind.max)}</b> Max
          </span>
        </div>
      </Panel>
      <Panel title="Feature Correlations" code="Pearson correlation" className="wide-panel">
        <div className="table-scroll">
          <table className="data-table heatmap">
            <thead>
              <tr>
                <th scope="col">Feature</th>
                {data.correlation.features.map((key) => (
                  <th scope="col" key={key}>
                    {featureLabel(key)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {data.correlation.features.map((key, i) => (
                <tr key={key}>
                  <th scope="row">{featureLabel(key)}</th>
                  {data.correlation.matrix[i].map((value, j) => (
                    <td
                      key={data.correlation.features[j]}
                      style={{
                        background:
                          value === null
                            ? undefined
                            : `color-mix(in srgb, var(--${value < 0 ? "blue" : "oxblood"}) ${Math.abs(value) * 32}%, var(--card-light))`,
                      }}
                    >
                      {value === null ? "—" : value.toFixed(2)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="caption">
          Correlation needs varying values and at least two observations. Unavailable coefficients
          appear as a dash.
        </p>
      </Panel>
      <Panel title="Filtered Weather Statistics" className="wide-panel">
        <StatisticsTable stats={data.feature_statistics} />
        {(["no rain", "rain"] as const)
          .filter((name) => data.class_counts[name] > 0)
          .map((name) => (
            <details key={name} className="class-stats">
              <summary>{name === "rain" ? "Rain" : "No Rain"} observations</summary>
              <StatisticsTable stats={data.grouped_statistics[name]} />
            </details>
          ))}
      </Panel>
    </div>
  );
}

function PressureChart({ bands }: { bands: Band[] }) {
  const max = Math.max(...bands.map((band) => band.total), 1);
  const positions = bands.map((band, index) => [
    8 + (index / Math.max(1, bands.length - 1)) * 84,
    94 - (band.total / max) * 82,
  ]);
  const coordinates = positions.map(([x, y]) => `${x},${y}`).join(" ");
  return (
    <div className="line-chart">
      <svg
        viewBox="0 0 100 100"
        preserveAspectRatio="none"
        role="group"
        aria-label="Pressure band counts"
      >
        <defs>
          <linearGradient id="pressure-area" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0" stopColor="#466A86" stopOpacity=".32" />
            <stop offset="1" stopColor="#466A86" stopOpacity="0" />
          </linearGradient>
        </defs>
        <polygon points={`8,100 ${coordinates} 92,100`} fill="url(#pressure-area)" />
        <polyline
          points={coordinates}
          fill="none"
          stroke="#1E2A36"
          strokeWidth="2"
          vectorEffect="non-scaling-stroke"
        />
        {positions.map(([x, y], index) => (
          <circle
            key={bands[index].min}
            cx={x}
            cy={y}
            r={2.4}
            fill="var(--oxblood)"
            tabIndex={0}
            aria-label={`${binDetail(bands[index], "hPa")} · ${count(bands[index].total)} observations`}
          >
            <title>{binDetail(bands[index], "hPa")}</title>
          </circle>
        ))}
      </svg>
      <div>
        {bands
          .filter((_, index) => index % 2 === 0)
          .map((band) => (
            <span key={band.min}>{bandLabel(band)}</span>
          ))}
      </div>
      <p className="caption">Pressure bands (hPa) · Vertical scale 0–{count(max)} observations</p>
    </div>
  );
}

export function Intelligence({ model, enabled }: { model: ModelResource; enabled: boolean }) {
  const diagnostics = useRead("diagnostics", undefined, enabled);
  const info = model.data;
  const metrics = diagnostics.data?.metrics_holdout;
  return (
    <div className="page-enter">
      <PageHeader
        kicker="Technical brief / RF-C5"
        title="Model Intelligence"
        description="Inspect the fitted forest, holdout results, and limits of the educational dataset."
      />
      {metrics ? (
        <div className="model-metrics">
          <Metric
            value={percent(metrics.accuracy)}
            label="Accuracy"
            sub="Verified holdout"
            tone="green"
          />
          <Metric value={String(metrics.precision_rain)} label="Precision" sub="Rain class" />
          <Metric value={String(metrics.recall_rain)} label="Recall" sub="Rain class" />
          <Metric value={metrics.f1_rain.toFixed(6)} label="F1-score" sub="Rain class" tone="red" />
          <Metric
            value={String(metrics.roc_auc)}
            label="ROC-AUC"
            sub="Ranking quality"
            tone="blue"
          />
          <Metric
            value={String(metrics.pr_auc_average_precision)}
            label="Average precision"
            sub="Rain class"
          />
        </div>
      ) : (
        <ReadState {...diagnostics} />
      )}
      <div className="intelligence-grid">
        <Panel title="Model Specification" code="Classifier registry">
          {info ? (
            <div className="spec-list">
              <div>
                <span>Algorithm</span>
                <strong>{info.algorithm.replace(/([a-z])([A-Z])/g, "$1 $2")}</strong>
              </div>
              <div>
                <span>Dataset</span>
                <strong>
                  {count(info.dataset_rows)} observations · {count(info.train_rows)} train /{" "}
                  {count(info.test_rows)} holdout
                </strong>
              </div>
              <div>
                <span>Features</span>
                <strong>
                  {info.features.length} · {info.features.map(featureLabel).join(", ")}
                </strong>
              </div>
              <div>
                <span>Classes</span>
                <strong>
                  {info.class_mapping["no rain"]} No Rain / {info.class_mapping.rain} Rain
                </strong>
              </div>
              <div>
                <span>Cross-validation</span>
                <strong>
                  {info.cross_validation.folds} folds · best Rain F1{" "}
                  {info.cross_validation.best_score.toFixed(8)}
                </strong>
              </div>
              {Object.entries(info.best_params).map(([key, value]) => (
                <div key={key}>
                  <span>{key}</span>
                  <strong>{value === null ? "None" : String(value)}</strong>
                </div>
              ))}
              <div>
                <span>Model identifier</span>
                <strong>{info.model_version}</strong>
              </div>
            </div>
          ) : (
            <ReadState {...model} />
          )}
        </Panel>
        <Panel
          title="Feature Importance"
          code="Relative impurity importance"
          className="feature-full"
        >
          {diagnostics.data && <FeatureBars data={diagnostics.data.feature_importance} full />}
        </Panel>
        <Panel title="Confusion Matrix" code="Verified holdout">
          {diagnostics.data && <Confusion data={diagnostics.data} />}
        </Panel>
        <ForestView enabled={enabled} />
        <Panel
          title="Limitations & Responsible Use"
          code="Educational model"
          className="limitations"
        >
          {info && (
            <div className="limitation-item">
              <span>01</span>
              <div>
                <strong>Class imbalance</strong>
                <p>
                  Rain accounts for {count(info.target_counts.rain)} observations (
                  {percent(info.target_counts.rain / info.dataset_rows)}). Review Rain precision,
                  recall, and F1 alongside accuracy.
                </p>
              </div>
            </div>
          )}
          <div className="limitation-item">
            <span>02</span>
            <div>
              <strong>Dataset boundaries</strong>
              <p>
                The CSV contains no dates, locations, or forecast horizons. Performance describes
                this dataset’s holdout. Profiles beyond observed ranges carry additional
                uncertainty.
              </p>
            </div>
          </div>
          <div className="limitation-item">
            <span>03</span>
            <div>
              <strong>Uncalibrated class estimates</strong>
              <p>
                Use the estimated probabilities to compare model outputs. Consult operational
                weather sources for safety and planning decisions.
              </p>
            </div>
          </div>
        </Panel>
      </div>
    </div>
  );
}

function Confusion({ data }: { data: Diagnostics }) {
  const { labels, matrix } = data.confusion_matrix;
  const [[tn, fp], [fn, tp]] = matrix;
  return (
    <>
      <div
        className="matrix"
        role="table"
        aria-label="Confusion matrix with actual classes as rows and predicted classes as columns"
      >
        <div role="row" className="matrix-row">
          <span role="columnheader">Actual / Predicted</span>
          <b role="columnheader">Pred. {labels[0]}</b>
          <b role="columnheader">Pred. {labels[1]}</b>
        </div>
        <div role="row" className="matrix-row">
          <b role="rowheader">Actual {labels[0]}</b>
          <strong role="cell">
            {tn}
            <small>True negative</small>
          </strong>
          <strong role="cell" className="matrix-warn">
            {fp}
            <small>False positive</small>
          </strong>
        </div>
        <div role="row" className="matrix-row">
          <b role="rowheader">Actual {labels[1]}</b>
          <strong role="cell" className="matrix-warn">
            {fn}
            <small>False negative</small>
          </strong>
          <strong role="cell" className="matrix-good">
            {tp}
            <small>True positive</small>
          </strong>
        </div>
      </div>
      <p className="caption">
        {count(data.test_rows)} observations · Actual class on rows, predicted class on columns
      </p>
    </>
  );
}

function ForestView({ enabled }: { enabled: boolean }) {
  const [tree, setTree] = useState(0);
  const [path, setPath] = useState<number[]>([0]);
  const [treeCount, setTreeCount] = useState(0);
  const response = useRead("forest", { tree, node: path.at(-1)!, depth: 2 }, enabled);
  const data = response.data;
  if (data && treeCount !== data.tree_count) setTreeCount(data.tree_count);
  return (
    <Panel title="How the Forest Decides" code="Fitted tree explorer" className="forest-panel">
      <div className="tree-controls">
        <label>
          Estimator{" "}
          <select
            aria-label="Select estimator"
            value={tree}
            disabled={!treeCount}
            onChange={(event) => {
              setTree(Number(event.target.value));
              setPath([0]);
            }}
          >
            {Array.from({ length: treeCount }, (_, index) => (
              <option value={index} key={index}>
                Tree {index + 1}
              </option>
            ))}
          </select>
        </label>
        {path.length > 1 && (
          <button className="button button--secondary" onClick={() => setPath(path.slice(0, -1))}>
            Previous view
          </button>
        )}
      </div>
      <ReadState {...response} />
      {data && (
        <>
          <p className="caption">
            {data.tree_count} trees · {data.feature_count} features · {count(data.total_nodes)}{" "}
            nodes · {count(data.total_leaves)} leaves · Depth {data.depth.min}–{data.depth.max}{" "}
            (mean {format(data.depth.mean)})
          </p>
          <p className="caption">
            Tree {data.selected_tree.index + 1} · depth {data.selected_tree.depth} ·{" "}
            {data.selected_tree.node_count} nodes · {data.selected_tree.leaves} leaves. Viewing from
            depth {data.selected_tree.root_depth}.
          </p>
          <div className="forest-visual real-forest">
            <Branch node={data.selected_tree.root} inspect={(id) => setPath([...path, id])} />
          </div>
          <p className="caption">
            Select a split to inspect deeper nodes. Leaves show the fitted Rain share of weighted
            samples. The forest averages tree probabilities.
          </p>
        </>
      )}
    </Panel>
  );
}

function Branch({
  node,
  inspect,
  edge,
}: {
  node: TreeNode;
  inspect: (id: number) => void;
  edge?: string;
}) {
  return (
    <div className="tree-branch">
      {edge && <span className="tree-edge">{edge}</span>}
      <div className="tree-node">
        <small>
          Node {node.id} · {node.samples} samples
        </small>
        {node.feature && node.threshold !== null ? (
          <strong>
            {featureLabel(node.feature)} ≤ {format(node.threshold, 4)}
          </strong>
        ) : (
          <strong>Leaf · {percent(node.class_distribution.Rain)} Rain</strong>
        )}
        {node.child_ids.length > 0 && node.children.length === 0 && (
          <button className="tree-inspect" onClick={() => inspect(node.id)}>
            Inspect node {node.id}
          </button>
        )}
      </div>
      {node.children.length > 0 && (
        <div className="tree-children">
          {node.children.map((child, index) => (
            <Branch
              key={child.id}
              node={child}
              inspect={inspect}
              edge={index === 0 ? "≤ threshold" : "> threshold"}
            />
          ))}
        </div>
      )}
    </div>
  );
}
