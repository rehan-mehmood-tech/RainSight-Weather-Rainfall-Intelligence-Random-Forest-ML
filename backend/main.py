import logging
from contextlib import asynccontextmanager
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import JSONResponse

from .analytics_service import Analytics
from .model_service import PROJECT, RainModel
from .schemas import (
    AnalyticsFilters,
    AnalyticsResult,
    ApiErrorResponse,
    ComparisonPredictions,
    ComparisonProfiles,
    ConfusionMatrix,
    DatasetSummary,
    Diagnostics,
    Forest,
    Health,
    Importance,
    ModelInfo,
    Prediction,
    ScenarioPredictions,
    ScenarioProfiles,
    WeatherProfile,
)

logger = logging.getLogger("uvicorn.error")
MAX_BODY = 8192


def error(status, message, request_id, details=None):
    return JSONResponse(
        status_code=status,
        content={
            "error": {"message": message, "details": details or []},
            "request_id": request_id,
        },
        headers={"X-Request-ID": request_id},
    )


class RequestEnvelope:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = dict(scope["headers"])
        try:
            request_id = str(UUID(headers.get(b"x-request-id", b"").decode("ascii")))
        except ValueError:
            request_id = str(uuid4())
        scope.setdefault("state", {})["request_id"] = request_id

        receive_request = receive
        if scope["method"] == "POST":
            content_type = (
                headers.get(b"content-type", b"").split(b";", 1)[0].strip().lower()
            )
            if content_type != b"application/json":
                await error(
                    415,
                    "Send a JSON request with Content-Type application/json.",
                    request_id,
                )(scope, receive, send)
                return
            body = bytearray()
            while True:
                event = await receive()
                if event["type"] == "http.disconnect":
                    return
                chunk = event.get("body", b"")
                if len(body) + len(chunk) > MAX_BODY:
                    await error(
                        413, "The request exceeds the 8 KiB limit.", request_id
                    )(scope, receive, send)
                    return
                body.extend(chunk)
                if not event.get("more_body"):
                    break

            buffered = {"type": "http.request", "body": bytes(body)}

            async def receive_request():
                nonlocal buffered
                if buffered is None:
                    return await receive()
                event, buffered = buffered, None
                return event

        async def send_with_id(message):
            if message["type"] == "http.response.start":
                message["headers"] = [
                    (key, value)
                    for key, value in message["headers"]
                    if key != b"x-request-id"
                ]
                message["headers"].append((b"x-request-id", request_id.encode("ascii")))
            await send(message)

        try:
            await self.app(scope, receive_request, send_with_id)
        except Exception:
            logger.exception("API request failed (request ID %s)", request_id)
            await error(
                500,
                "RainSight could not process the request. Please retry.",
                request_id,
            )(scope, receive, send)


@asynccontextmanager
async def lifespan(app):
    try:
        model = RainModel()
        analytics = Analytics(model.dataset)
        app.state.model = model
        app.state.analytics = analytics
    except Exception as exc:
        raise RuntimeError(
            f"RainSight startup verification failed: {exc} "
            "Restore the repository artifacts and install backend/requirements.txt."
        ) from exc
    yield


app = FastAPI(
    title=f"{PROJECT} API",
    version="1.0.0",
    lifespan=lifespan,
    responses={
        code: {"model": ApiErrorResponse} for code in (400, 413, 415, 422, 500, 503)
    },
)
app.add_middleware(RequestEnvelope)


@app.exception_handler(RequestValidationError)
async def invalid_request(request, exc):
    malformed = any(item["type"] == "json_invalid" for item in exc.errors())
    details = [
        {"field": ".".join(map(str, item["loc"])), "message": item["msg"]}
        for item in exc.errors()
    ]
    status = 400 if malformed else 422
    message = "Malformed JSON." if malformed else "Check the submitted values."
    return error(status, message, request.state.request_id, details)


@app.exception_handler(StarletteHTTPException)
async def http_error(request, exc):
    return error(exc.status_code, str(exc.detail), request.state.request_id)


@app.get("/health", response_model=Health)
def health(request: Request):
    model = getattr(request.app.state, "model", None)
    if model is None or not hasattr(request.app.state, "analytics"):
        raise HTTPException(503, "The model service is starting.")
    return {"status": "ready", "model_ready": True, "model_version": model.version}


@app.get("/model-info", response_model=ModelInfo)
def model_info(request: Request):
    return request.app.state.model.info()


@app.get("/dataset-summary", response_model=DatasetSummary)
def dataset_summary(request: Request):
    return request.app.state.analytics.summary()


@app.get("/analytics", response_model=AnalyticsResult)
def analytics(request: Request, filters: Annotated[AnalyticsFilters, Query()]):
    return request.app.state.analytics.query(filters)


@app.get("/feature-importance", response_model=list[Importance])
def feature_importance(request: Request):
    return request.app.state.model.feature_importance()


@app.get("/confusion-matrix", response_model=ConfusionMatrix)
def matrix(request: Request):
    return request.app.state.model.confusion_matrix()


@app.get("/model-diagnostics", response_model=Diagnostics)
def diagnostics(request: Request):
    model = request.app.state.model
    return {
        "metrics_holdout": model.metrics,
        "confusion_matrix": model.confusion_matrix(),
        "feature_importance": model.feature_importance(),
        "cross_validation": model.metadata["cross_validation"],
        "test_rows": model.metadata["test_rows"],
        "model_version": model.version,
    }


@app.get("/forest-insights", response_model=Forest)
def forest_insights(
    request: Request,
    tree: Annotated[int, Query(ge=0)] = 0,
    node: Annotated[int, Query(ge=0)] = 0,
    depth: Annotated[int, Query(ge=0, le=4)] = 2,
):
    model = request.app.state.model
    if tree >= model.forest.n_estimators:
        raise HTTPException(422, "Tree index is outside the fitted forest.")
    try:
        return model.tree(tree, node, depth)
    except IndexError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/predict", response_model=Prediction)
def predict(request: Request, profile: WeatherProfile):
    return request.app.state.model.predict({"profile": profile})["profile"]


@app.post("/scenarios", response_model=ScenarioPredictions)
def scenarios(request: Request, profiles: ScenarioProfiles):
    return request.app.state.model.predict(dict(profiles))


@app.post("/compare", response_model=ComparisonPredictions)
def compare(request: Request, profiles: ComparisonProfiles):
    return request.app.state.model.predict(dict(profiles))
