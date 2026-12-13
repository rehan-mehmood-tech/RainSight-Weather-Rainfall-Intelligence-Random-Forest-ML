import { useEffect, useRef, useState } from "react";
import { useRead, type Prediction } from "./api";
import { Logo, Icon, Alert, count } from "./ui";
import { Analytics, Dashboard, Intelligence } from "./archive-pages";
import { Comparison, Predictor, ScenarioSimulator } from "./weather-pages";

type Page = "dashboard" | "predictor" | "simulator" | "analytics" | "comparison" | "intelligence";

const nav: { id: Page; label: string; code: string; icon: string }[] = [
  { id: "dashboard", label: "Dashboard", code: "OPS", icon: "⌁" },
  { id: "predictor", label: "Rainfall Predictor", code: "PRD", icon: "↧" },
  { id: "simulator", label: "Scenario Simulator", code: "SIM", icon: "⇄" },
  { id: "analytics", label: "Weather Analytics", code: "ANL", icon: "⌗" },
  { id: "comparison", label: "Profile Comparison", code: "CMP", icon: "◫" },
  { id: "intelligence", label: "Model Intelligence", code: "MLI", icon: "◇" },
];

export default function App() {
  const [page, setPage] = useState<Page>("dashboard");
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [lastPrediction, setLastPrediction] = useState<Prediction>();
  const [serviceUnavailable, setServiceUnavailable] = useState(false);
  const health = useRead("health");
  const connected = health.data?.model_ready === true;
  const ready = connected && !serviceUnavailable;
  const model = useRead("modelInfo", undefined, connected);
  const current = nav.find((item) => item.id === page);
  const status = ready
    ? "Model ready"
    : health.error || serviceUnavailable
      ? "Model unavailable"
      : "Connecting to model";
  const menu = useRef<HTMLButtonElement>(null);
  const closeButton = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    function available() {
      setServiceUnavailable(false);
    }
    function unavailable() {
      setServiceUnavailable(true);
    }
    window.addEventListener("rainsight:api-available", available);
    window.addEventListener("rainsight:api-unavailable", unavailable);
    return () => {
      window.removeEventListener("rainsight:api-available", available);
      window.removeEventListener("rainsight:api-unavailable", unavailable);
    };
  }, []);

  useEffect(() => {
    if (!sidebarOpen) return;
    closeButton.current?.focus();
    function escape(event: KeyboardEvent) {
      if (event.key === "Escape") {
        setSidebarOpen(false);
        requestAnimationFrame(() => menu.current?.focus());
      }
    }
    const narrow = window.matchMedia("(max-width: 820px)");
    function resize() {
      if (!narrow.matches) setSidebarOpen(false);
    }
    document.addEventListener("keydown", escape);
    narrow.addEventListener("change", resize);
    return () => {
      document.removeEventListener("keydown", escape);
      narrow.removeEventListener("change", resize);
    };
  }, [sidebarOpen]);

  function closeMenu() {
    setSidebarOpen(false);
    requestAnimationFrame(() => menu.current?.focus());
  }

  function go(next: Page) {
    setPage(next);
    setSidebarOpen(false);
    const scrollport = document.querySelector("html[data-streamlit] main");
    (scrollport ?? window).scrollTo({ top: 0, behavior: "instant" });
    if (sidebarOpen) requestAnimationFrame(() => menu.current?.focus());
  }

  return (
    <div className="app-shell">
      <aside id="station-sidebar" className={`sidebar ${sidebarOpen ? "sidebar--open" : ""}`}>
        <div className="sidebar-top">
          <Logo />
          <button
            ref={closeButton}
            className="sidebar-close"
            aria-label="Close navigation"
            onClick={closeMenu}
          >
            ×
          </button>
        </div>
        <div className="station-stamp">
          <span>RS-01</span>
          <div>
            <b>Aviation weather module</b>
            <small>Educational classification system</small>
          </div>
        </div>
        <nav aria-label="Primary navigation">
          <span className="nav-label">Operations directory</span>
          {nav.map((item, index) => (
            <button
              className={page === item.id ? "active" : ""}
              aria-current={page === item.id ? "page" : undefined}
              onClick={() => go(item.id)}
              key={item.id}
            >
              <i>{item.icon}</i>
              <span>
                {item.label}
                <small>
                  {item.code} / 0{index + 1}
                </small>
              </span>
              <b>→</b>
            </button>
          ))}
        </nav>
        <div className="sidebar-meta">
          <div>
            <span>Dataset</span>
            <b>{model.data ? `${count(model.data.dataset_rows)} records` : "—"}</b>
          </div>
          <div>
            <span>Model</span>
            <b>{model.data ? model.data.algorithm.replace(/([a-z])([A-Z])/g, "$1 $2") : "—"}</b>
          </div>
          <div className="model-ready" data-ready={ready} role="status">
            <i />
            <span>
              <b>{status}</b>
              <small>{ready ? "Artifact and holdout verified" : "RainSight API"}</small>
            </span>
          </div>
          <small className="sidebar-disclaimer">Educational weather profiles</small>
        </div>
      </aside>
      {sidebarOpen && (
        <button className="scrim" tabIndex={-1} aria-label="Close menu" onClick={closeMenu} />
      )}
      <main inert={sidebarOpen} tabIndex={0} aria-label="RainSight workspace">
        <div className="mobile-bar">
          <button
            ref={menu}
            onClick={() => setSidebarOpen(true)}
            aria-label="Open navigation"
            aria-expanded={sidebarOpen}
            aria-controls="station-sidebar"
          >
            <Icon name="menu" />
          </button>
          <Logo compact />
          <span>{current?.code}</span>
        </div>
        <div className="top-rail">
          <span>RAINSIGHT / {current?.code}</span>
          <div data-ready={ready}>
            <i />
            {status}
          </div>
        </div>
        <div className="content">
          {health.error && <Alert retry={health.retry}>{health.error}</Alert>}
          {health.busy && (
            <div className="connection-banner" role="status">
              Connecting to the model service. The first request may take longer while it starts.
            </div>
          )}
          {page === "dashboard" && (
            <Dashboard
              go={go}
              model={model}
              result={lastPrediction}
              onResult={setLastPrediction}
              enabled={connected}
            />
          )}
          <div hidden={page !== "predictor"}>
            <Predictor ranges={model.data?.feature_ranges} onResult={setLastPrediction} />
          </div>
          <div hidden={page !== "simulator"}>
            <ScenarioSimulator />
          </div>
          <div hidden={page !== "analytics"}>
            <Analytics enabled={connected && page === "analytics"} />
          </div>
          <div hidden={page !== "comparison"}>
            <Comparison />
          </div>
          {page === "intelligence" && <Intelligence model={model} enabled={connected} />}
        </div>
        <footer>
          <span>RS-01 / WEATHER CLASSIFICATION MODULE</span>
          {model.data && (
            <span>
              {model.data.features.length} model inputs ·{" "}
              {Object.keys(model.data.class_mapping).length} classes
            </span>
          )}
        </footer>
      </main>
    </div>
  );
}
