# RainSight — Weather & Rainfall Intelligence

RainSight classifies a submitted weather-condition profile as **Rain** or **No Rain**. It pairs a fitted Random Forest with an interactive explorer for the original observations, model-assisted comparison of profiles, and an inspection view of the fitted decision trees. The React interface preserves the original Figma Make vintage aviation weather station, including its analog instruments, parchment panels, oxblood accents, and station navigation.

[GitHub repository](https://github.com/rehan-mehmood-tech/RainSight-Weather-Rainfall-Intelligence-Random-Forest-ML)

## Dataset and classifier

The [educational dataset](weather_forecast_data.csv) has 2,500 records, including 2,186 No Rain (87.44%) and 314 Rain (12.56%). Each row records a condition profile and the Rain target. It has no dates, times, cities, locations, or forecast horizons.

| Model input in training order | Unit |
| --- | --- |
| Temperature | °C |
| Humidity | % |
| Wind_Speed | km/h |
| Cloud_Cover | % |
| Pressure | hPa |

The target maps No Rain to `0` and Rain to `1`. A Random Forest can learn nonlinear thresholds and interactions among the five inputs. The fitted classifier averages the trees’ class probabilities and predicts the class with the highest average.

The [training notebook](Rain_Sight_weather_predictor__Random_Forest_ML_.ipynb) validates the ordered columns, normalizes class labels, rejects duplicate rows, and uses an 80/20 stratified split with seed 42. It searches 48 hyperparameter combinations using five-fold shuffled stratified cross-validation, scoring on Rain F1. The best cross-validation F1 was **0.998019801980198**. The selected settings were `class_weight="balanced"`, `max_depth=None`, `max_features=None`, `min_samples_leaf=1`, and `n_estimators=100`, with `random_state=42` and `n_jobs=1`.

## Verified holdout results

At startup, the API loads the trusted `atmosiq_random_forest.joblib` once, checks the fitted type, ordered input names, classes, tree count, parameters, and feature importance, then reproduces the notebook’s 500-record holdout. It serves traffic only after the dataset, artifact, and [metadata](model_metadata.json) agree.

| Measure | Holdout result |
| --- | ---: |
| Accuracy | 0.998 (99.80%) |
| Rain precision | 0.984375 |
| Rain recall | 1.0 |
| Rain F1 | 0.9921259842519685 |
| ROC-AUC | 1.0 |
| Average precision | 1.0 |

| Actual class | Predicted No Rain | Predicted Rain |
| --- | ---: | ---: |
| No Rain | 436 | 1 |
| Rain | 0 | 63 |

Fitted impurity importance is 51.96% Humidity, 31.28% Cloud Cover, 16.76% Temperature, and approximately zero for Pressure and Wind Speed. These values describe the fitted splits and cannot establish causation.

The model was trained on an educational dataset. The unusually high holdout scores describe that dataset and do not establish operational forecasting performance. Class probabilities are uncalibrated. RainSight has no time- or location-specific forecasts. Outside-range profiles are identified without changing the submitted values.

## Workspaces

| Workspace | What it does |
| --- | --- |
| Dashboard | Shows verified holdout results, dataset totals, observed humidity bands, fitted feature importance, and the last submitted prediction. |
| Rainfall Predictor | Submits five conditions, shows the two model-estimated class probabilities, and lists any inputs outside dataset bounds. |
| Scenario Simulator | Compares an editable baseline with two scenarios. Copy the baseline, change inputs, and compare the returned probabilities. |
| Weather Analytics | Intersects class and numeric-range filters, updates all charts and tables from the same observations, and exports the filtered band counts. |
| Profile Comparison | Runs two complete profiles and shows condition deltas, instrument readings, and the change in the model’s Rain estimate. |
| Model Intelligence | Shows verified metrics, the confusion matrix, fitted importance, forest structure, and a drill-down view of selected decision trees. |

## Architecture

```mermaid
flowchart LR
    Browser["User browser"] --> Host["Streamlit Community Cloud"]
    Host --> Frame["React and TypeScript component"]
    Frame -->|"Allowlisted operation and request ID"| Bridge["Streamlit server-side bridge"]
    Bridge -->|"HTTP"| API["FastAPI on Render"]
    API --> Forest["Fitted Random Forest and metadata"]
    API --> CSV["Historical weather CSV"]
```

React 19 renders the existing CSS and SVG charts and instruments. Vite builds the web bundle. FastAPI, Pydantic, Uvicorn, scikit-learn, Joblib, pandas, NumPy, and SciPy serve and verify the artifacts. Streamlit loads the compiled React component and forwards browser operations to FastAPI on the server. The embedding preserves React state through Streamlit reruns, uses session-scoped request IDs, and confines scrolling to the app viewport.

## Local development

Use Python 3.13, Node 22.12+ or Node 24, and pnpm. The artifact was verified locally with Python 3.13.18, scikit-learn 1.6.1, NumPy 2.4.6, pandas 2.2.3, and Joblib 1.6.0. Create and activate a Python 3.13 virtual environment before running the commands. On Windows, activate it with `.venv\Scripts\Activate.ps1`. On macOS or Linux, use `source .venv/bin/activate`.

```sh
python -m pip install --only-binary=:all: -r backend/requirements.txt -r frontend/requirements.txt
pnpm install --frozen-lockfile
python -m backend.model_service
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open the Figma Make preview if it is already running. For a standalone Vite checkout, run `pnpm dev` and open `http://localhost:8443`. Vite proxies `/api` to `http://127.0.0.1:8000` by default. For a different backend, set `API_BASE_URL` before running Vite or Streamlit.

To run the embedded production bundle locally, first build React and then start Streamlit from the repository root.

```sh
pnpm build:streamlit
python -m streamlit run frontend/app.py
```

Set the Streamlit server’s `API_BASE_URL` in its environment, or copy [the example](.streamlit/secrets.example.toml) to `.streamlit/secrets.toml`. Open the local URL shown by Streamlit. Set the variable with `export API_BASE_URL=http://127.0.0.1:8000` on macOS or Linux, or with `$env:API_BASE_URL = 'http://127.0.0.1:8000'` in PowerShell. The URL is read server-side and must point to the API origin without a path or query string.

## API

Interactive Swagger documentation is available at `/docs`. Each prediction accepts a strict JSON profile with all five named inputs. Missing, unexpected, nonnumeric, nonfinite, and physically invalid fields are rejected. Requests larger than 8 KiB are rejected. For pressure, the interface accepts positive values up to 1,200 hPa. Finite values outside the observed training ranges return warnings with the applicable bounds.

| Method and route | Response |
| --- | --- |
| `GET /health` | Startup verification and model identifier |
| `GET /model-info` | Feature contract, metadata, parameters, verified metrics, and limitations |
| `GET /dataset-summary` | Observation totals, class percentages, feature summaries, and bands |
| `GET /analytics` | Filtered counts, bands, rain occurrence rates, correlations, and grouped statistics |
| `GET /feature-importance` | Sorted fitted impurity importance |
| `GET /confusion-matrix` | Verified counts with actual and predicted axis labels |
| `GET /model-diagnostics` | Holdout metrics, confusion matrix, and fitted importance |
| `GET /forest-insights` | Forest depth and size summaries, plus a fitted tree or subtree |
| `POST /predict` | Class, both probabilities, submitted conditions, input warnings, version, and disclaimer |
| `POST /scenarios` | Predictions for `baseline`, `scenario_a`, and `scenario_b` |
| `POST /compare` | Predictions for `profile_a` and `profile_b` |

For analytics, combine `rain=rain` or `rain=no rain` with inclusive `_min` and `_max` bounds, such as `humidity_min=90` and `wind_speed_max=10`. Forest queries accept zero-based `tree` and `node` indices and a displayed depth of 0–4. The API accepts a UUID in `X-Request-ID` and returns the effective ID in its response headers. Structured errors include a user-facing message and field details where available.

## Deployment

1. Connect the GitHub repository to Render and create a Blueprint from [render.yaml](render.yaml). It declares a free Python web service, loads dependencies from binary wheels, starts Uvicorn on `0.0.0.0:$PORT`, and checks `/health`. Once deployed, open `https://<your-render-service>/health` and confirm `model_ready` is true. [Render Blueprint reference](https://render.com/docs/blueprint-spec)
2. In Streamlit Community Cloud, select the same repository and branch, set the entry point to `frontend/app.py`, and choose Python 3.13 in Advanced settings. Set `API_BASE_URL = "https://<your-render-service>"` in the app’s secrets. Deploy and run an example prediction from the generated app URL. [Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
3. After frontend edits, run `pnpm build:streamlit` and include the updated `frontend/build/` files in the same commit. The deployed Streamlit service uses the checked-in bundle and installs dependencies from `frontend/requirements.txt`.

Render’s free service can sleep when idle. The app displays a startup message while it waits and provides a retry after a timeout. Public deployment URLs will be added once the services have been published and verified. [Render free service behavior](https://render.com/docs/free)

## Testing

```sh
python -m pip install -r tests/requirements.txt
python -m playwright install chromium
pnpm typecheck
pnpm build
pnpm build:streamlit
python -m ruff check backend frontend tests
python -m pytest -q
```

Browser tests start the API, the Vite production preview, and Streamlit on local ephemeral ports. They exercise the six pages, form submissions, errors and retries, analytics download, fitted-tree navigation, nine viewport widths, and the server-side Streamlit bridge. Set `RAIN_BROWSER_CHANNEL=msedge` to use a locally installed Microsoft Edge. Set `RAIN_CAPTURE_SCREENSHOTS=1` when refreshing the screenshots below.

## Screenshots

| Workspace | Local screenshot |
| --- | --- |
| Dashboard | [Desktop](docs/screenshots/01-dashboard.png) · [Mobile](docs/screenshots/07-mobile-view.png) |
| Rainfall Predictor | [Desktop](docs/screenshots/02-rainfall-predictor.png) |
| Scenario Simulator | [Desktop](docs/screenshots/03-scenario-simulator.png) |
| Weather Analytics | [Desktop](docs/screenshots/04-weather-analytics.png) |
| Profile Comparison | [Desktop](docs/screenshots/05-profile-comparison.png) |
| Model Intelligence | [Desktop](docs/screenshots/06-model-intelligence.png) |

## Author and acknowledgements

**Rehan Mehmood**

Special thanks to Sir Zeeshan Ali for his mentorship and guidance in practical Machine Learning.
