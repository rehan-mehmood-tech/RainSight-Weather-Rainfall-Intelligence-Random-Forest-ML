"""Allowlisted server-side transport for the RainSight component."""

import json
import math
import re
from urllib.parse import urlsplit
from uuid import UUID

import requests

FEATURES = {"Temperature", "Humidity", "Wind_Speed", "Cloud_Cover", "Pressure"}
FILTERS = {"rain"} | {
    f"{name.lower()}_{edge}" for name in FEATURES for edge in ("min", "max")
}
OPERATIONS = {
    "health": ("GET", "/health", set(), None),
    "modelInfo": ("GET", "/model-info", set(), None),
    "datasetSummary": ("GET", "/dataset-summary", set(), None),
    "analytics": ("GET", "/analytics", FILTERS, None),
    "diagnostics": ("GET", "/model-diagnostics", set(), None),
    "forest": ("GET", "/forest-insights", {"tree", "node", "depth"}, None),
    "predict": ("POST", "/predict", set(), None),
    "scenarios": (
        "POST",
        "/scenarios",
        set(),
        {"baseline", "scenario_a", "scenario_b"},
    ),
    "compare": ("POST", "/compare", set(), {"profile_a", "profile_b"}),
}
RESPONSE_LIMIT = 256 * 1024


def failure(request_id, message, status=503):
    return {
        "id": request_id,
        "ok": False,
        "status": status,
        "error": {"message": message, "details": []},
    }


def request_id(message):
    if not isinstance(message, dict):
        return None
    raw = message.get("id")
    if not isinstance(raw, str) or len(raw) != 36:
        return None
    try:
        return raw if str(UUID(raw)) == raw else None
    except ValueError:
        return None


def numeric(value):
    return type(value) in (int, float) and math.isfinite(value)


def profile(value):
    return (
        isinstance(value, dict)
        and set(value) == FEATURES
        and all(numeric(item) for item in value.values())
    )


def upstream(message, base_url):
    identifier = request_id(message)
    if identifier is None:
        return None
    operation = message.get("operation")
    if (
        not isinstance(operation, str)
        or operation not in OPERATIONS
        or set(message) - {"id", "operation", "query", "body"}
    ):
        return failure(identifier, "Unsupported RainSight request.", 400)

    method, path, allowed, names = OPERATIONS[operation]
    query, body = message.get("query", {}), message.get("body")
    if not isinstance(query, dict) or set(query) - allowed:
        return failure(identifier, "Invalid analytics or tree filters.", 400)
    try:
        for key, value in query.items():
            if key == "rain":
                if value not in ("rain", "no rain"):
                    return failure(identifier, "Invalid rainfall filter.", 400)
            elif not numeric(value):
                return failure(identifier, "Filters must be finite numbers.", 400)
        if method == "POST":
            valid = (
                profile(body)
                if names is None
                else (
                    isinstance(body, dict)
                    and set(body) == names
                    and all(profile(item) for item in body.values())
                )
            )
            if not valid:
                return failure(
                    identifier, "Complete all five numeric fields in each profile.", 422
                )
        elif body is not None:
            return failure(identifier, "This request does not accept a profile.", 400)
    except OverflowError:
        return failure(identifier, "Use finite numeric values.", 400)

    try:
        parsed = urlsplit(base_url)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path not in ("", "/")
            or parsed.query
            or parsed.fragment
        ):
            return failure(
                identifier,
                "The model service URL is missing or invalid. Ask the app operator to check API_BASE_URL.",
            )
        with requests.request(
            method,
            base_url.rstrip("/") + path,
            params=query,
            json=body,
            headers={"X-Request-ID": identifier, "Accept": "application/json"},
            timeout=(8, 75),
            allow_redirects=False,
            stream=True,
        ) as response:
            status = response.status_code
            if status in (502, 503, 504):
                return failure(
                    identifier,
                    "The model service may be starting. Please retry shortly.",
                    status,
                )
            if not re.match(
                r"^application/json(?:\s*;|$)",
                response.headers.get("Content-Type", ""),
                re.I,
            ):
                return failure(
                    identifier,
                    "The model service returned an unreadable response.",
                    502,
                )
            contents = bytearray()
            for chunk in response.iter_content(8192):
                contents.extend(chunk)
                if len(contents) > RESPONSE_LIMIT:
                    return failure(
                        identifier,
                        "The model service response exceeded its size limit.",
                        502,
                    )
            payload = json.loads(contents, parse_constant=reject_constant)
            if (
                200 <= status < 300
                and response.headers.get("X-Request-ID") == identifier
            ):
                return {"id": identifier, "ok": True, "status": status, "data": payload}
            if (
                400 <= status < 500
                and isinstance(payload, dict)
                and isinstance(payload.get("error"), dict)
            ):
                return {
                    "id": identifier,
                    "ok": False,
                    "status": status,
                    "error": payload["error"],
                }
            return failure(
                identifier,
                "The model service could not complete the request. Please retry.",
                502,
            )
    except requests.Timeout:
        return failure(
            identifier,
            "The model service took too long to respond. It may be starting. Please retry.",
            504,
        )
    except requests.RequestException:
        return failure(
            identifier, "The model service is unreachable. Please retry shortly."
        )
    except (ValueError, RecursionError):
        return failure(
            identifier, "The model service returned an unreadable response.", 502
        )


def reject_constant(value):
    raise ValueError(f"Nonfinite JSON value: {value}")
