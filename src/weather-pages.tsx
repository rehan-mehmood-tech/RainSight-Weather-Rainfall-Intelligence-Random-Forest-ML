import { useState } from "react";
import {
  features,
  useWrite,
  type Comparison as Pair,
  type Feature,
  type Prediction,
  type Range,
  type Scenarios,
  type Weather,
} from "./api";
import {
  Alert,
  Empty,
  Gauge,
  Icon,
  Loading,
  PageHeader,
  Panel,
  StatusPill,
  featureLabel,
  format,
  percent,
  points,
} from "./ui";

type Draft = Record<Feature, string>;
const float32Max = 3.4028234663852886e38;
export const inputs = {
  Temperature: {
    unit: "°C",
    min: -273.15,
    max: float32Max,
    dial: [-10, 50],
    step: 0.1,
    hint: "Enter air temperature in degrees Celsius.",
  },
  Humidity: {
    unit: "%",
    min: 0,
    max: 100,
    dial: [0, 100],
    step: 1,
    hint: "Enter relative humidity from 0 to 100%.",
  },
  Wind_Speed: {
    unit: "km/h",
    min: 0,
    max: float32Max,
    dial: [0, 25],
    step: 0.1,
    hint: "Enter a nonnegative wind speed.",
  },
  Cloud_Cover: {
    unit: "%",
    min: 0,
    max: 100,
    dial: [0, 100],
    step: 1,
    hint: "Enter the percentage of sky covered by clouds.",
  },
  Pressure: {
    unit: "hPa",
    min: 0,
    max: 1200,
    dial: [940, 1060],
    step: 1,
    hint: "Enter a positive pressure up to 1,200 hPa.",
  },
} satisfies Record<
  Feature,
  { unit: string; min: number; max: number; dial: [number, number]; step: number; hint: string }
>;

export const example: Weather = {
  Temperature: 24.8,
  Humidity: 86,
  Wind_Speed: 18.4,
  Cloud_Cover: 92,
  Pressure: 1006,
};
const baseline: Weather = {
  Temperature: 25,
  Humidity: 58,
  Wind_Speed: 12,
  Cloud_Cover: 40,
  Pressure: 1017,
};
const exampleB: Weather = {
  Temperature: 24,
  Humidity: 91,
  Wind_Speed: 9,
  Cloud_Cover: 94,
  Pressure: 1002,
};
const toDraft = (weather: Weather) =>
  Object.fromEntries(features.map((feature) => [feature, String(weather[feature])])) as Draft;
const readValue = (raw: string) =>
  raw.trim() && Number.isFinite(Number(raw)) ? Number(raw) : undefined;

function issue(feature: Feature, raw: string) {
  const value = readValue(raw);
  const { min, max, hint } = inputs[feature];
  if (value === undefined) return "Enter a finite number.";
  if (value < min || value > max || (feature === "Pressure" && value === 0)) {
    return value > max && max === float32Max
      ? "This number exceeds the model’s supported numeric range."
      : hint;
  }
}

function conditions(value: Draft) {
  if (features.some((feature) => issue(feature, value[feature]))) return null;
  return Object.fromEntries(
    features.map((feature) => [feature, Number(value[feature])]),
  ) as Weather;
}

function WeatherInputs({
  value,
  onChange,
  compact = false,
  ranges,
}: {
  value: Draft;
  onChange: (next: Draft) => void;
  compact?: boolean;
  ranges?: Record<Feature, Range>;
}) {
  return (
    <div className={`weather-inputs ${compact ? "weather-inputs--compact" : ""}`}>
      {features.map((feature) => {
        const meta = inputs[feature];
        const invalid = issue(feature, value[feature]);
        const range = ranges?.[feature];
        return (
          <label className={`field ${invalid ? "field--invalid" : ""}`} key={feature}>
            <span className="field-label">
              {featureLabel(feature)}
              <b>{meta.unit}</b>
            </span>
            <span className="input-wrap">
              <input
                type="number"
                inputMode="decimal"
                step="any"
                value={value[feature]}
                aria-label={featureLabel(feature)}
                aria-invalid={Boolean(invalid)}
                required
                onChange={(event) => onChange({ ...value, [feature]: event.target.value })}
              />
              <span aria-hidden="true">{meta.unit}</span>
            </span>
            {(invalid || !compact) && (
              <small>
                {invalid ??
                  (range
                    ? `Dataset range ${format(range.min)}–${format(range.max)} ${meta.unit}`
                    : meta.hint)}
              </small>
            )}
          </label>
        );
      })}
    </div>
  );
}

export function WeatherGauges({ weather }: { weather: Partial<Weather> }) {
  return (
    <div className="gauges">
      {(["Temperature", "Humidity", "Pressure"] as const).map((feature) => {
        const meta = inputs[feature];
        return (
          <Gauge
            key={feature}
            label={feature}
            value={weather[feature]}
            unit={meta.unit}
            min={meta.dial[0]}
            max={meta.dial[1]}
            accent={feature === "Humidity"}
          />
        );
      })}
    </div>
  );
}

function DraftGauges({ draft }: { draft: Draft }) {
  const reading = Object.fromEntries(
    features.map((feature) => [feature, readValue(draft[feature])]),
  );
  return (
    <div className="input-gauges">
      <WeatherGauges weather={reading} />
    </div>
  );
}

function Warnings({ result }: { result: Prediction }) {
  if (!result.input_warnings.length) return null;
  return (
    <Alert warning>
      <b>Outside the observed dataset range.</b>
      <ul>
        {result.input_warnings.map(({ feature, submitted, min, max }) => (
          <li key={feature}>
            {featureLabel(feature)} submitted at {format(submitted)} {inputs[feature].unit}.
            Observed range {format(min, 4)}–{format(max, 4)}.
          </li>
        ))}
      </ul>
    </Alert>
  );
}

function PredictionResult({ result }: { result: Prediction }) {
  return (
    <div className="result-content" aria-live="polite">
      <div className="result-hero">
        <div>
          <span className="eyebrow">Predicted class</span>
          <h3>{result.predicted_label}</h3>
          <StatusPill label={result.predicted_label} />
        </div>
        <Gauge
          label="Model-estimated Rain probability"
          value={result.rain_probability * 100}
          unit="%"
          min={0}
          max={100}
          accent={result.predicted_class === 1}
        />
      </div>
      <div className="split-probabilities">
        {(
          [
            ["Rain", result.rain_probability],
            ["No Rain", result.no_rain_probability],
          ] as const
        ).map(([label, value]) => (
          <div key={label}>
            <span>{label} class estimate</span>
            <strong>{percent(value)}</strong>
            <i>
              <b style={{ width: percent(value) }} />
            </i>
          </div>
        ))}
      </div>
      <div className="rationale">
        <span className="eyebrow">Reading the result</span>
        <p>{result.disclaimer}</p>
      </div>
      <div className="summary-values" aria-label="Submitted conditions">
        {features.map((feature) => (
          <span key={feature}>
            <b>
              {result.submitted_conditions[feature]} {inputs[feature].unit}
            </b>{" "}
            {featureLabel(feature)}
          </span>
        ))}
      </div>
      <Warnings result={result} />
    </div>
  );
}

export function Predictor({
  onResult,
  ranges,
}: {
  onResult: (data: Prediction) => void;
  ranges?: Record<Feature, Range>;
}) {
  const [draft, setDraft] = useState(() => toDraft(example));
  const response = useWrite("predict");
  const profile = conditions(draft);
  function submit() {
    if (profile) void response.run(profile, onResult);
  }
  function edit(value: Draft) {
    response.clear();
    setDraft(value);
  }
  return (
    <div className="page-enter">
      <PageHeader
        kicker="Prediction console / RF-C5"
        title="Rainfall Predictor"
        description="Submit a five-variable weather profile for Random Forest classification."
      />
      <div className="predictor-grid">
        <Panel title="Field Conditions" code="Five-variable input">
          <form
            onSubmit={(event) => {
              event.preventDefault();
              submit();
            }}
            noValidate
          >
            <WeatherInputs value={draft} onChange={edit} ranges={ranges} />
            <DraftGauges draft={draft} />
            {!profile && <Alert>Complete all five fields using valid values.</Alert>}
            <div className="form-actions">
              <button className="button button--primary" disabled={!profile || response.busy}>
                {response.busy ? "Calculating…" : "Predict Rainfall"} <Icon name="arrow" />
              </button>
              <button
                type="button"
                className="button button--secondary"
                onClick={() => edit(toDraft(example))}
              >
                <Icon name="reset" /> Reset
              </button>
            </div>
          </form>
        </Panel>
        <Panel title="Classification Output" code="Model response" className="result-panel">
          {response.busy ? (
            <Loading>Evaluating your weather profile…</Loading>
          ) : response.error ? (
            <Alert retry={submit}>{response.error}</Alert>
          ) : response.data ? (
            <PredictionResult result={response.data} />
          ) : (
            <Empty title="No prediction yet">
              Edit the example conditions and run the model to see the classification.
            </Empty>
          )}
        </Panel>
      </div>
      <div className="disclaimer">
        <b>Educational model notice</b>
        <span>
          RainSight classifies submitted weather conditions using an educational dataset. For
          weather-related decisions, consult operational meteorological services.
        </span>
      </div>
    </div>
  );
}

const scenarioLabels = { baseline: "Baseline", scenario_a: "Scenario A", scenario_b: "Scenario B" };
const scenarioKeys = ["baseline", "scenario_a", "scenario_b"] as const;
const scenarioDefaults: Scenarios<Draft> = {
  baseline: toDraft(baseline),
  scenario_a: toDraft({
    Temperature: 22,
    Humidity: 78,
    Wind_Speed: 19,
    Cloud_Cover: 77,
    Pressure: 1009,
  }),
  scenario_b: toDraft(exampleB),
};

export function ScenarioSimulator() {
  const [active, setActive] = useState<(typeof scenarioKeys)[number]>("baseline");
  const [drafts, setDrafts] = useState(scenarioDefaults);
  const response = useWrite("scenarios");
  const selected = drafts[active];
  const selectedResult = response.data?.[active];
  const parsed = scenarioKeys.map((key) => conditions(drafts[key]));
  const incomplete = scenarioKeys
    .filter((_, index) => !parsed[index])
    .map((key) => scenarioLabels[key]);
  function edit(next: Draft) {
    response.clear();
    setDrafts((previous) => ({ ...previous, [active]: next }));
  }
  function submit() {
    const [baseline, scenario_a, scenario_b] = parsed;
    if (baseline && scenario_a && scenario_b)
      void response.run({ baseline, scenario_a, scenario_b });
  }
  return (
    <div className="page-enter">
      <PageHeader
        kicker="What-if board / SIM-03"
        title="Scenario Simulator"
        description="Edit a baseline and two scenarios, then measure how the fitted classifier responds."
      />
      <div className="scenario-tabs" role="tablist" aria-label="Scenario profiles">
        {scenarioKeys.map((key, index) => (
          <button
            type="button"
            role="tab"
            id={`tab-${key}`}
            aria-controls="scenario-editor"
            aria-selected={active === key}
            tabIndex={active === key ? 0 : -1}
            className={active === key ? "active" : ""}
            onClick={() => setActive(key)}
            key={key}
            onKeyDown={(event) => {
              const offsets: Record<string, number> = {
                ArrowLeft: -1,
                ArrowUp: -1,
                ArrowRight: 1,
                ArrowDown: 1,
                Home: -index,
                End: scenarioKeys.length - index - 1,
              };
              const offset = offsets[event.key];
              if (offset === undefined) return;
              event.preventDefault();
              const next =
                scenarioKeys[(index + offset + scenarioKeys.length) % scenarioKeys.length];
              setActive(next);
              document.getElementById(`tab-${next}`)?.focus();
            }}
          >
            <span>0{index + 1}</span>
            {scenarioLabels[key]}
            {response.data && <StatusPill label={response.data[key].predicted_label} />}
          </button>
        ))}
      </div>
      <div className="sim-grid">
        <Panel title={`${scenarioLabels[active]} Conditions`} code="Editable profile">
          <form
            id="scenario-editor"
            role="tabpanel"
            aria-labelledby={`tab-${active}`}
            onSubmit={(event) => {
              event.preventDefault();
              submit();
            }}
            noValidate
          >
            <WeatherInputs value={selected} onChange={edit} />
            <div className="slider-bank">
              {features.slice(0, 4).map((feature) => {
                const meta = inputs[feature];
                const value = readValue(selected[feature]);
                return (
                  <label key={feature}>
                    <span>
                      {featureLabel(feature)}
                      <b>
                        {selected[feature]} {meta.unit}
                      </b>
                    </span>
                    <input
                      type="range"
                      min={meta.dial[0]}
                      max={meta.dial[1]}
                      step={meta.step}
                      aria-label={`${featureLabel(feature)} adjustment`}
                      disabled={value === undefined || value < meta.dial[0] || value > meta.dial[1]}
                      value={value ?? meta.dial[0]}
                      onChange={(event) => edit({ ...selected, [feature]: event.target.value })}
                    />
                  </label>
                );
              })}
            </div>
            {incomplete.length > 0 && (
              <Alert>Complete the conditions for {incomplete.join(", ")}.</Alert>
            )}
            <div className="form-actions">
              <button
                className="button button--primary"
                disabled={incomplete.length > 0 || response.busy}
              >
                {response.busy ? "Calculating…" : "Run Scenarios"} <Icon name="arrow" />
              </button>
              {active !== "baseline" && (
                <button
                  type="button"
                  className="button button--secondary"
                  onClick={() => edit(drafts.baseline)}
                >
                  Copy Baseline
                </button>
              )}
              <button
                type="button"
                className="button button--secondary"
                onClick={() => {
                  response.clear();
                  setDrafts(scenarioDefaults);
                  setActive("baseline");
                }}
              >
                <Icon name="reset" /> Reset
              </button>
            </div>
          </form>
        </Panel>
        <Panel
          title="Probability Comparison"
          code="Model-estimated classes"
          className="scenario-results"
        >
          {response.busy ? (
            <Loading>Evaluating three scenarios…</Loading>
          ) : response.error ? (
            <Alert retry={submit}>{response.error}</Alert>
          ) : response.data && selectedResult ? (
            <>
              <div className="scenario-bars">
                {scenarioKeys.map((key) => {
                  const result = response.data![key];
                  return (
                    <div className={active === key ? "selected" : ""} key={key}>
                      <header>
                        <span>{scenarioLabels[key]}</span>
                        <StatusPill label={result.predicted_label} />
                      </header>
                      <strong>{percent(result.rain_probability)}</strong>
                      <i>
                        <b style={{ height: percent(result.rain_probability) }} />
                      </i>
                      <small>Rain estimate</small>
                      <small>{percent(result.no_rain_probability)} No Rain</small>
                    </div>
                  );
                })}
              </div>
              <div className="difference-summary">
                <span className="eyebrow">Difference from baseline</span>
                <strong>
                  {points(
                    (selectedResult.rain_probability - response.data.baseline.rain_probability) *
                      100,
                  )}{" "}
                  percentage points
                </strong>
                <p>
                  Differences describe how the model responds to the submitted conditions. These
                  comparisons cannot establish cause or forecast weather.
                </p>
              </div>
              <Warnings result={selectedResult} />
            </>
          ) : (
            <Empty title="No scenarios evaluated">
              Run the model to compare class estimates across all three profiles.
            </Empty>
          )}
        </Panel>
      </div>
    </div>
  );
}

const comparisonDefaults: Pair<Draft> = {
  profile_a: toDraft(baseline),
  profile_b: toDraft(exampleB),
};
const comparisonKeys = ["profile_a", "profile_b"] as const;

export function Comparison() {
  const [drafts, setDrafts] = useState(comparisonDefaults);
  const response = useWrite("compare");
  const [profile_a, profile_b] = comparisonKeys.map((key) => conditions(drafts[key]));
  const [a, b] = comparisonKeys.map((key) => response.data?.[key]);
  function submit() {
    if (profile_a && profile_b) void response.run({ profile_a, profile_b });
  }
  return (
    <div className="page-enter">
      <PageHeader
        kicker="Station analysis / CMP-02"
        title="Profile Comparison"
        description="Compare two submitted weather profiles and their estimated classes side by side."
      />
      <form
        onSubmit={(event) => {
          event.preventDefault();
          submit();
        }}
        noValidate
      >
        <div className="profile-grid">
          {comparisonKeys.map((key, index) => {
            const name = index === 0 ? "A" : "B";
            const result = response.data?.[key];
            return (
              <div className="profile-cell" key={key}>
                {index === 1 && (
                  <div className="versus" aria-hidden="true">
                    VS
                  </div>
                )}
                <Panel title={`Profile ${name}`} code={`Station profile / ${name}`}>
                  <WeatherInputs
                    value={drafts[key]}
                    onChange={(next) => {
                      response.clear();
                      setDrafts((previous) => ({ ...previous, [key]: next }));
                    }}
                    compact
                  />
                  <DraftGauges draft={drafts[key]} />
                  {result && (
                    <>
                      <div className="profile-result">
                        <StatusPill label={result.predicted_label} />
                        <strong>
                          {percent(result.rain_probability)}
                          <small> Rain estimate</small>
                        </strong>
                        <i>
                          <b style={{ width: percent(result.rain_probability) }} />
                        </i>
                        <span>{percent(result.no_rain_probability)} No Rain estimate</span>
                      </div>
                      <Warnings result={result} />
                    </>
                  )}
                </Panel>
              </div>
            );
          })}
        </div>
        {(!profile_a || !profile_b) && (
          <Alert>Both profiles need five valid inputs to run a comparison.</Alert>
        )}
        <div className="form-actions comparison-actions">
          <button
            className="button button--primary"
            disabled={!profile_a || !profile_b || response.busy}
          >
            {response.busy ? "Comparing…" : "Compare Profiles"} <Icon name="arrow" />
          </button>
          <button
            type="button"
            className="button button--secondary"
            onClick={() => {
              response.clear();
              setDrafts(comparisonDefaults);
            }}
          >
            <Icon name="reset" /> Reset
          </button>
        </div>
      </form>
      <Panel title="Comparative Reading" code="Profile deltas" className="comparison-result">
        {response.busy ? (
          <Loading>Evaluating both profiles…</Loading>
        ) : response.error ? (
          <Alert retry={submit}>{response.error}</Alert>
        ) : a && b ? (
          <ComparisonResult a={a} b={b} />
        ) : (
          <Empty title="No comparison yet">
            Submit both profiles to see condition differences and the change in the model estimate.
          </Empty>
        )}
      </Panel>
    </div>
  );
}

function ComparisonResult({ a, b }: { a: Prediction; b: Prediction }) {
  const shift = (b.rain_probability - a.rain_probability) * 100;
  return (
    <>
      <div className="comparison-summary">
        <div>
          <span>Classification</span>
          <strong>
            {a.predicted_label} <i>→</i> {b.predicted_label}
          </strong>
        </div>
        <div>
          <span>Rain estimate change</span>
          <strong className={shift > 0 ? "red-text" : ""}>{points(shift)} pts</strong>
        </div>
        <div>
          <span>Interpretation</span>
          <p>
            Profile B has a {shift === 0 ? "matching" : shift > 0 ? "higher" : "lower"}{" "}
            model-estimated Rain probability.
          </p>
        </div>
      </div>
      <div className="delta-table">
        <div className="delta-heading">
          <span>Feature</span>
          <b>A</b>
          <i />
          <b>B</b>
          <strong>B − A</strong>
        </div>
        {features.map((feature) => {
          const first = a.submitted_conditions[feature];
          const second = b.submitted_conditions[feature];
          const delta = second - first;
          const { dial, unit } = inputs[feature];
          return (
            <div key={feature}>
              <span>{featureLabel(feature)}</span>
              <b>
                {format(first)} {unit}
              </b>
              <i>
                <em
                  style={{
                    left: `${Math.max(4, Math.min(96, 50 + (delta / (dial[1] - dial[0])) * 100))}%`,
                  }}
                />
              </i>
              <b>
                {format(second)} {unit}
              </b>
              <strong className={delta > 0 ? "up" : delta < 0 ? "down" : ""}>
                {points(delta)}
              </strong>
            </div>
          );
        })}
      </div>
    </>
  );
}
