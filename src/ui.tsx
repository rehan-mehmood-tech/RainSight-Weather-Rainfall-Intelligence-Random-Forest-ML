export function Logo({ compact = false }: { compact?: boolean }) {
  return (
    <div className={`brand ${compact ? "brand--compact" : ""}`}>
      <svg className="brand-mark" viewBox="0 0 64 64" aria-hidden="true">
        <path d="M32 5 55 17v22L32 58 9 39V17Z" fill="#7A1F24" />
        <path d="M32 9 51 19v18L32 53 13 37V19Z" fill="#F5EEDC" />
        <path d="M16 28h10l6-9 6 9h10" fill="none" stroke="#1E2A36" strokeWidth="3" />
        <path
          d="M22 32h20M27 37l-2 5m9-5-2 7m9-7-2 5"
          stroke="#7A1F24"
          strokeWidth="2.6"
          strokeLinecap="round"
        />
        <circle cx="32" cy="20" r="3" fill="#A97C3A" />
      </svg>
      {!compact && (
        <div>
          <strong>RainSight</strong>
          <span>Weather & Rainfall Intelligence</span>
        </div>
      )}
    </div>
  );
}

export function Icon({ name }: { name: "menu" | "arrow" | "reset" | "download" }) {
  const paths = {
    menu: <path d="M4 7h16M4 12h16M4 17h16" />,
    arrow: <path d="M5 12h14m-5-5 5 5-5 5" />,
    reset: <path d="M5 6v5h5M6 11a7 7 0 1 1 2 6" />,
    download: <path d="M12 3v12m-4-4 4 4 4-4M5 20h14" />,
  };
  return (
    <svg
      className="icon"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
    >
      {paths[name]}
    </svg>
  );
}

export function Panel({
  title,
  code,
  children,
  className = "",
  action,
}: {
  title?: string;
  code?: string;
  children: React.ReactNode;
  className?: string;
  action?: React.ReactNode;
}) {
  return (
    <section className={`panel ${className}`}>
      {title && (
        <header className="panel-head">
          <div>
            {code && <span className="eyebrow">{code}</span>}
            <h2>{title}</h2>
          </div>
          {action}
        </header>
      )}
      {children}
    </section>
  );
}

export function PageHeader({
  kicker,
  title,
  description,
  action,
}: {
  kicker: string;
  title: string;
  description: string;
  action?: React.ReactNode;
}) {
  return (
    <header className="page-head">
      <div>
        <span className="eyebrow">{kicker}</span>
        <h1>{title}</h1>
        <p>{description}</p>
      </div>
      {action}
    </header>
  );
}

const dialTicks = Array.from({ length: 26 }, (_, index) => index * 10 - 125);

export function Gauge({
  label,
  value,
  unit,
  min,
  max,
  accent = false,
}: {
  label: string;
  value?: number;
  unit: string;
  min: number;
  max: number;
  accent?: boolean;
}) {
  const angle =
    value === undefined ? null : -125 + Math.max(0, Math.min(1, (value - min) / (max - min))) * 250;
  const reading =
    value === undefined
      ? "No reading"
      : `${value} ${unit}${value < min || value > max ? " (beyond dial scale)" : ""}`;
  return (
    <div
      className={`gauge ${accent ? "gauge--accent" : ""}`}
      role="img"
      aria-label={`${label}, ${reading}. Scale ${min} to ${max} ${unit}`}
    >
      <div className="gauge-face">
        <div className="gauge-ticks" />
        <span className="gauge-min">{min}</span>
        <span className="gauge-max">{max}</span>
        <svg className="gauge-dial" viewBox="0 0 100 100" aria-hidden="true">
          {dialTicks.map((tick, index) => (
            <line
              key={tick}
              x1="50"
              x2="50"
              y1="8"
              y2={index % 5 === 0 ? 15 : 11}
              transform={`rotate(${tick} 50 50)`}
            />
          ))}
          {angle !== null && (
            <g className="gauge-needle-svg" style={{ transform: `rotate(${angle}deg)` }}>
              <path d="M48.5 51 50 14 51.5 51Z" />
            </g>
          )}
        </svg>
        <div className="gauge-pin" />
        <div className="gauge-readout">
          <strong title={reading}>{value === undefined ? "—" : format(value)}</strong>
          <small>{unit}</small>
        </div>
      </div>
      <span className="gauge-label">{label}</span>
    </div>
  );
}

export const count = (value: number) => value.toLocaleString("en-US");
export const format = (value: number, digits = 2) =>
  Math.abs(value) >= 1e6
    ? value.toExponential(2)
    : new Intl.NumberFormat("en-US", { maximumFractionDigits: digits }).format(value);
export const percent = (fraction: number) => `${(fraction * 100).toFixed(2)}%`;
export const points = (value: number) => `${value > 0 ? "+" : ""}${format(value)}`;
export const featureLabel = (key: string) => key.replaceAll("_", " ");

export function Alert({
  children,
  retry,
  warning = false,
}: {
  children: React.ReactNode;
  retry?: () => void;
  warning?: boolean;
}) {
  return (
    <div
      className={`alert alert--${warning ? "warning" : "error"}`}
      role={warning ? "status" : "alert"}
    >
      {children}
      {retry && (
        <button type="button" className="button button--secondary retry-button" onClick={retry}>
          Retry
        </button>
      )}
    </div>
  );
}

export function Loading({
  children = "Waiting for the model service…",
}: {
  children?: React.ReactNode;
}) {
  return (
    <div className="loading-state" role="status">
      <div className="radar-loader" aria-hidden="true">
        <i />
      </div>
      <strong>{children}</strong>
      <span>The first request may take longer while the service starts.</span>
    </div>
  );
}

export function Empty({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="empty-state">
      <div className="empty-symbol" aria-hidden="true">
        RF
      </div>
      <strong>{title}</strong>
      <p>{children}</p>
    </div>
  );
}

export function StatusPill({ label }: { label: "Rain" | "No Rain" }) {
  return (
    <span
      className={`status-pill ${label === "Rain" ? "status-pill--rain" : "status-pill--clear"}`}
    >
      <i />
      {label}
    </span>
  );
}

export function Metric({
  value,
  label,
  sub,
  tone,
}: {
  value: string;
  label: string;
  sub?: string;
  tone?: "red" | "green" | "blue";
}) {
  return (
    <div className={`metric ${tone ? `metric--${tone}` : ""}`}>
      <strong>{value}</strong>
      <span>{label}</span>
      {sub && <small>{sub}</small>}
    </div>
  );
}
