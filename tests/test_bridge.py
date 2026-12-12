from uuid import uuid4

import pytest
import requests

from frontend import bridge


@pytest.mark.parametrize(
    "change",
    [
        {"operation": "https://example.com"},
        {"operation": "health", "path": "/docs"},
        {"operation": "health", "query": {"target": "https://example.com"}},
        {"operation": "forest", "query": {"depth": "3"}},
        {"operation": "analytics", "query": {"rain": "maybe"}},
        {"operation": "analytics", "query": {"humidity_min": float("nan")}},
        {"operation": "predict", "body": {"Humidity": 2}},
        {"operation": "scenarios", "body": {}},
    ],
)
def test_rejects_invalid_transport_requests(monkeypatch, change):
    def unexpected(*args, **kwargs):
        pytest.fail("Bridge should reject this request before making an HTTP call")

    monkeypatch.setattr(requests, "request", unexpected)
    message = {"id": str(uuid4()), **change}
    result = bridge.upstream(message, "https://rainsight.invalid")
    assert result["id"] == message["id"]
    assert not result["ok"]
    assert result["status"] in (400, 422)


def test_bridge_handles_disconnect_and_bad_configuration(monkeypatch):
    def timeout(*args, **kwargs):
        raise requests.Timeout

    monkeypatch.setattr(requests, "request", timeout)
    message = {"id": str(uuid4()), "operation": "health"}
    assert bridge.upstream(message, "")["status"] == 503
    assert bridge.upstream(message, "https://rainsight.invalid")["status"] == 504
    assert bridge.upstream({"id": "../arbitrary"}, "https://rainsight.invalid") is None


def test_bridge_forwards_only_registered_route(monkeypatch, weather):
    class Response:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def iter_content(self, _):
            yield b'{"predicted_class":1}'

    identifier = str(uuid4())

    def send(method, url, **options):
        assert (method, url) == ("POST", "https://rainsight.invalid/predict")
        assert options["allow_redirects"] is False
        assert options["json"] == weather
        response = Response()
        response.headers = {
            "Content-Type": "application/json",
            "X-Request-ID": options["headers"]["X-Request-ID"],
        }
        return response

    monkeypatch.setattr(requests, "request", send)
    result = bridge.upstream(
        {"id": identifier, "operation": "predict", "body": weather},
        "https://rainsight.invalid",
    )
    assert result == {
        "id": identifier,
        "ok": True,
        "status": 200,
        "data": {"predicted_class": 1},
    }
