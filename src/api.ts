import { useCallback, useEffect, useRef, useState } from "react";

export const features = [
  "Temperature",
  "Humidity",
  "Wind_Speed",
  "Cloud_Cover",
  "Pressure",
] as const;
export type Feature = (typeof features)[number];
export type Weather = Record<Feature, number>;
export type Label = "No Rain" | "Rain";
type ClassKey = "no rain" | "rain";
export type Range = { min: number; max: number };
export type Stats = Range & { mean: number; median: number; p75: number };
export type Band = Range & {
  includes_max: boolean;
  rain: number;
  no_rain: number;
  total: number;
  rain_rate: number | null;
};
export type Importance = { feature: Feature; importance: number };
type Metrics = Record<
  | "accuracy"
  | "precision_rain"
  | "recall_rain"
  | "f1_rain"
  | "roc_auc"
  | "pr_auc_average_precision",
  number
>;
export type Prediction = {
  predicted_class: 0 | 1;
  predicted_label: Label;
  rain_probability: number;
  no_rain_probability: number;
  submitted_conditions: Weather;
  input_warnings: (Range & { feature: Feature; submitted: number })[];
  model_version: string;
  disclaimer: string;
};
export type Scenarios<T> = { baseline: T; scenario_a: T; scenario_b: T };
export type Comparison<T> = { profile_a: T; profile_b: T };
type Parameters = Record<string, string | number | boolean | null>;
export type ModelInfo = {
  project: string;
  task: string;
  algorithm: string;
  model_version: string;
  dataset_rows: number;
  dataset_columns: string[];
  target: string;
  features: Feature[];
  class_mapping: Record<ClassKey, number>;
  target_counts: Record<ClassKey, number>;
  train_rows: number;
  test_rows: number;
  split: { test_size: number; stratified: boolean; random_state: number };
  best_params: Parameters;
  model_parameters: Parameters;
  metrics_holdout: Metrics;
  feature_ranges: Record<Feature, Range>;
  cross_validation: { folds: number; scoring: string; best_score: number };
  versions: Record<string, string>;
  evaluation_limitations: string[];
};
export type DatasetSummary = {
  total_observations: number;
  class_counts: Record<ClassKey, number>;
  class_percentages: Record<ClassKey, number>;
  feature_statistics: Partial<Record<Feature, Stats>>;
  distributions: Record<Feature, Band[]>;
};
export type Analytics = DatasetSummary & {
  grouped_statistics: Record<ClassKey, Partial<Record<Feature, Stats>>>;
  correlation: { features: Feature[]; matrix: (number | null)[][] };
};
export type Diagnostics = {
  metrics_holdout: Metrics;
  confusion_matrix: {
    labels: Label[];
    matrix: number[][];
    class_order: (0 | 1)[];
    rows: "actual";
    columns: "predicted";
  };
  feature_importance: Importance[];
  test_rows: number;
  cross_validation: ModelInfo["cross_validation"];
  model_version: string;
};
export type TreeNode = {
  id: number;
  samples: number;
  impurity: number;
  class_distribution: Record<Label, number>;
  feature: Feature | null;
  threshold: number | null;
  children: TreeNode[];
  child_ids: number[];
};
export type Forest = {
  tree_count: number;
  feature_count: number;
  total_nodes: number;
  total_leaves: number;
  depth: Range & { mean: number };
  best_params: Parameters;
  selected_tree: {
    index: number;
    depth: number;
    root_depth: number;
    node_count: number;
    leaves: number;
    root: TreeNode;
  };
};
export type Query = Record<string, string | number>;
type Health = { status: "ready"; model_ready: true; model_version: string };
type Results = {
  health: Health;
  modelInfo: ModelInfo;
  datasetSummary: DatasetSummary;
  analytics: Analytics;
  diagnostics: Diagnostics;
  forest: Forest;
  predict: Prediction;
  scenarios: Scenarios<Prediction>;
  compare: Comparison<Prediction>;
};
type Bodies = { predict: Weather; scenarios: Scenarios<Weather>; compare: Comparison<Weather> };
type Operation = keyof Results;
type WriteOperation = keyof Bodies;
type ReadOperation = Exclude<Operation, WriteOperation>;
const routes: Record<Operation, string> = {
  health: "/health",
  modelInfo: "/model-info",
  datasetSummary: "/dataset-summary",
  analytics: "/analytics",
  diagnostics: "/model-diagnostics",
  forest: "/forest-insights",
  predict: "/predict",
  scenarios: "/scenarios",
  compare: "/compare",
};
type Message = { id: string; operation: Operation; query?: Query; body?: Bodies[WriteOperation] };
type Failure = { message: string; details?: { field: string; message: string }[] };

class ApiError extends Error {
  constructor(
    message: string,
    readonly status = 0,
  ) {
    super(message);
  }
}

const networkMessage =
  "The model service is unreachable. It may be starting. Please retry shortly.";
const timeoutMessage = "The model service took too long to respond. Please retry shortly.";
const invalidMessage = "The model service returned an unreadable response. Please retry.";
const record = (value: unknown): value is Record<string, unknown> =>
  value !== null && typeof value === "object" && !Array.isArray(value);
const numeric = (value: unknown): value is number =>
  typeof value === "number" && Number.isFinite(value);
const list = (value: unknown, check: (item: unknown) => boolean) =>
  Array.isArray(value) && value.every(check);
const member = (value: unknown) => features.some((feature) => feature === value);
const numbers = (value: unknown, keys: readonly string[]) =>
  record(value) && keys.every((key) => numeric(value[key]));
const classKeys = ["rain", "no rain"];
const metricKeys = [
  "accuracy",
  "precision_rain",
  "recall_rain",
  "f1_rain",
  "roc_auc",
  "pr_auc_average_precision",
];
const limits = (value: unknown) => numbers(value, ["min", "max"]);
const stats = (value: unknown) =>
  record(value) &&
  Object.entries(value).every(
    ([key, stat]) => member(key) && numbers(stat, ["min", "max", "mean", "median", "p75"]),
  );
const band = (value: unknown) =>
  record(value) &&
  numbers(value, ["min", "max", "rain", "no_rain", "total"]) &&
  typeof value.includes_max === "boolean" &&
  (value.rain_rate === null || numeric(value.rain_rate));
const unit = (value: unknown) => numeric(value) && value >= 0 && value <= 1 + 1e-12;
const label = (value: unknown) => value === "Rain" || value === "No Rain";
const text = (value: unknown) => typeof value === "string";
function prediction(value: unknown): boolean {
  return (
    record(value) &&
    (value.predicted_class === 0 || value.predicted_class === 1) &&
    label(value.predicted_label) &&
    unit(value.rain_probability) &&
    unit(value.no_rain_probability) &&
    numbers(value.submitted_conditions, features) &&
    text(value.model_version) &&
    text(value.disclaimer) &&
    list(
      value.input_warnings,
      (item) => record(item) && member(item.feature) && numbers(item, ["min", "max", "submitted"]),
    )
  );
}
function summary(value: unknown): value is Record<string, unknown> {
  return (
    record(value) &&
    numeric(value.total_observations) &&
    numbers(value.class_counts, classKeys) &&
    numbers(value.class_percentages, classKeys) &&
    stats(value.feature_statistics) &&
    record(value.distributions) &&
    features.every((key) => list((value.distributions as Record<string, unknown>)[key], band))
  );
}
function treeNode(value: unknown, remaining: number): boolean {
  return (
    remaining >= 0 &&
    record(value) &&
    numbers(value, ["id", "samples", "impurity"]) &&
    numbers(value.class_distribution, ["Rain", "No Rain"]) &&
    list(value.child_ids, numeric) &&
    (value.feature === null || member(value.feature)) &&
    (value.threshold === null || numeric(value.threshold)) &&
    list(value.children, (item) => treeNode(item, remaining - 1))
  );
}
const contracts: Record<Operation, (data: unknown) => boolean> = {
  health: (data) =>
    record(data) &&
    data.model_ready === true &&
    data.status === "ready" &&
    text(data.model_version),
  modelInfo: (data) =>
    record(data) &&
    text(data.algorithm) &&
    text(data.model_version) &&
    list(data.features, member) &&
    numbers(data, ["dataset_rows", "train_rows", "test_rows"]) &&
    numbers(data.target_counts, classKeys) &&
    numbers(data.class_mapping, classKeys) &&
    numbers(data.metrics_holdout, metricKeys) &&
    numbers(data.cross_validation, ["folds", "best_score"]) &&
    list(data.evaluation_limitations, text) &&
    record(data.best_params) &&
    record(data.feature_ranges) &&
    features.every((key) => limits((data.feature_ranges as Record<string, unknown>)[key])),
  datasetSummary: summary,
  analytics: (data) =>
    summary(data) &&
    record(data.grouped_statistics) &&
    stats(data.grouped_statistics.rain) &&
    stats(data.grouped_statistics["no rain"]) &&
    record(data.correlation) &&
    list(data.correlation.features, member) &&
    list(data.correlation.matrix, (row) => list(row, (value) => value === null || numeric(value))),
  diagnostics: (data) =>
    record(data) &&
    numbers(data.metrics_holdout, metricKeys) &&
    numeric(data.test_rows) &&
    record(data.confusion_matrix) &&
    list(data.confusion_matrix.labels, label) &&
    Array.isArray(data.confusion_matrix.matrix) &&
    data.confusion_matrix.matrix.length === 2 &&
    data.confusion_matrix.matrix.every(
      (row) => Array.isArray(row) && row.length === 2 && row.every(numeric),
    ) &&
    list(
      data.feature_importance,
      (item) => record(item) && member(item.feature) && unit(item.importance),
    ),
  forest: (data) =>
    record(data) &&
    numbers(data, ["tree_count", "feature_count", "total_nodes", "total_leaves"]) &&
    numbers(data.depth, ["min", "max", "mean"]) &&
    record(data.selected_tree) &&
    numbers(data.selected_tree, ["index", "depth", "root_depth", "node_count", "leaves"]) &&
    treeNode(data.selected_tree.root, 4),
  predict: prediction,
  scenarios: (data) =>
    record(data) && [data.baseline, data.scenario_a, data.scenario_b].every(prediction),
  compare: (data) => record(data) && [data.profile_a, data.profile_b].every(prediction),
};

function errorFrom(value: unknown, status: number) {
  if (!record(value) || typeof value.message !== "string")
    return new ApiError(networkMessage, status);
  const { message, details } = value as Failure;
  const rendered = Array.isArray(details)
    ? details
        .slice(0, 5)
        .filter((item) => record(item) && text(item.field) && text(item.message))
        .map(
          ({ field, message: detail }) =>
            `${field.replace(/^(body|query)\.?/, "").replaceAll("_", " ") || "Input"}: ${detail}`,
        )
    : [];
  return new ApiError([message, ...rendered].join(" "), status);
}

type Pending = {
  message: Message;
  resolve: (value: unknown) => void;
  reject: (error: unknown) => void;
  close: () => void;
};
const embedded = import.meta.env.MODE === "streamlit";
const queue: Pending[] = [];
let active: Pending | undefined;
let ready = false;
function sendToHost(type: string, fields = {}) {
  window.parent.postMessage({ isStreamlitMessage: true, type, ...fields }, window.location.origin);
}
function flush() {
  if (!ready || active) return;
  active = queue.shift();
  if (active)
    sendToHost("streamlit:setComponentValue", { value: active.message, dataType: "json" });
}
if (embedded) {
  window.addEventListener("message", (event) => {
    if (event.source !== window.parent || event.origin !== window.location.origin) return;
    if (event.data?.type !== "streamlit:render") return;
    if (!ready) {
      ready = true;
      sendToHost("streamlit:setFrameHeight", { height: window.innerHeight });
    }
    const response: unknown = event.data.args?.response;
    if (active && record(response) && response.id === active.message.id) {
      const pending = active;
      pending.close();
      if (response.ok === true) pending.resolve(response.data);
      else pending.reject(errorFrom(response.error, Number(response.status)));
    }
    flush();
  });
  sendToHost("streamlit:componentReady", { apiVersion: 1 });
}

function throughHost(message: Message, signal: AbortSignal) {
  return new Promise<unknown>((resolve, reject) => {
    const abort = () => {
      close();
      reject(signal.reason);
    };
    const pending: Pending = { message, resolve, reject, close };
    function close() {
      signal.removeEventListener("abort", abort);
      if (active === pending) active = undefined;
      const index = queue.indexOf(pending);
      if (index >= 0) queue.splice(index, 1);
      queueMicrotask(flush);
    }
    signal.throwIfAborted();
    signal.addEventListener("abort", abort, { once: true });
    queue.push(pending);
    flush();
  });
}

async function direct(message: Message, signal: AbortSignal) {
  const query = new URLSearchParams();
  Object.entries(message.query ?? {}).forEach(([key, value]) => query.set(key, String(value)));
  const base = import.meta.env.BASE_URL.replace(/\/$/, "");
  const response = await fetch(
    `${base}/api${routes[message.operation]}${query.size ? `?${query}` : ""}`,
    {
      method: message.body ? "POST" : "GET",
      signal,
      headers: {
        Accept: "application/json",
        "X-Request-ID": message.id,
        ...(message.body && { "Content-Type": "application/json" }),
      },
      body: message.body && JSON.stringify(message.body),
    },
  );
  if ([502, 503, 504].includes(response.status))
    throw new ApiError(networkMessage, response.status);
  const payload: unknown = await response.json().catch(() => {
    throw new ApiError(invalidMessage, response.status);
  });
  if (!response.ok) throw errorFrom(record(payload) && payload.error, response.status);
  if (response.headers.get("X-Request-ID") !== message.id) throw new ApiError(invalidMessage, 502);
  return payload;
}

const staticReads = new Set<ReadOperation>(["modelInfo", "datasetSummary", "diagnostics"]);
const cache = new Map<Operation, { until: number; value: unknown }>();

function newRequestId() {
  if (typeof crypto.randomUUID === "function") return crypto.randomUUID();
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  bytes[6] = (bytes[6] & 15) | 64;
  bytes[8] = (bytes[8] & 63) | 128;
  const hex = Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

async function request<K extends Operation>(
  operation: K,
  options: {
    body?: Bodies[WriteOperation];
    query?: Query;
    signal: AbortSignal;
    refresh?: boolean;
  },
): Promise<Results[K]> {
  const cacheable = staticReads.has(operation as ReadOperation);
  const cached = cache.get(operation);
  if (!options.refresh && cached && cached.until > Date.now()) return cached.value as Results[K];
  const deadline = AbortSignal.timeout(90_000);
  const signal = AbortSignal.any([deadline, options.signal]);
  const message: Message = {
    id: newRequestId(),
    operation,
    query: options.query,
    body: options.body,
  };
  try {
    const value = await (embedded ? throughHost(message, signal) : direct(message, signal));
    signal.throwIfAborted();
    if (!contracts[operation](value)) throw new ApiError(invalidMessage, 502);
    window.dispatchEvent(new Event("rainsight:api-available"));
    if (cacheable) cache.set(operation, { until: Date.now() + 5 * 60_000, value });
    return value as Results[K];
  } catch (error) {
    if (options.signal.aborted) throw error;
    const failure = deadline.aborted
      ? new ApiError(timeoutMessage, 504)
      : error instanceof ApiError
        ? error
        : new ApiError(networkMessage);
    if (!failure.status || failure.status >= 500)
      window.dispatchEvent(new Event("rainsight:api-unavailable"));
    throw failure;
  }
}

export type Load<T> = { data?: T; busy: boolean; error?: string };
export function useRead<K extends ReadOperation>(operation: K, query?: Query, enabled = true) {
  const [revision, setRevision] = useState(0);
  const encoded = JSON.stringify(query);
  const key = JSON.stringify([operation, encoded, revision, enabled]);
  const [state, setState] = useState<{ key: string; value: Load<Results[K]> }>();
  const retry = useCallback(() => setRevision((value) => value + 1), []);
  useEffect(() => {
    if (!enabled) return;
    const controller = new AbortController();
    request(operation, {
      query: encoded && JSON.parse(encoded),
      signal: controller.signal,
      refresh: revision > 0,
    })
      .then((data) => {
        if (!controller.signal.aborted) setState({ key, value: { busy: false, data } });
      })
      .catch((error: Error) => {
        if (!controller.signal.aborted)
          setState({ key, value: { busy: false, error: error.message } });
      });
    return () => controller.abort();
  }, [encoded, enabled, key, operation, revision]);
  return { ...(state?.key === key ? state.value : { busy: enabled }), retry };
}

export function useWrite<K extends WriteOperation>(operation: K) {
  const [state, setState] = useState<Load<Results[K]>>({ busy: false });
  const active = useRef<AbortController | null>(null);
  const clear = useCallback(() => {
    active.current?.abort();
    active.current = null;
    setState({ busy: false });
  }, []);
  useEffect(() => () => active.current?.abort(), []);
  async function run(body: Bodies[K], onSuccess?: (data: Results[K]) => void) {
    if (active.current) return;
    const controller = new AbortController();
    active.current = controller;
    setState({ busy: true });
    try {
      const data = await request(operation, { body, signal: controller.signal });
      if (!controller.signal.aborted) {
        setState({ data, busy: false });
        onSuccess?.(data);
      }
    } catch (error) {
      if (!controller.signal.aborted) setState({ busy: false, error: (error as Error).message });
    } finally {
      if (active.current === controller) active.current = null;
    }
  }
  return { ...state, run, clear };
}
