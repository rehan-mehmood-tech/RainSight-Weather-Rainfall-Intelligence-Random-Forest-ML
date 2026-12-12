import pytest
from fastapi.testclient import TestClient

from backend.main import app


@pytest.fixture(scope="session")
def api():
    with TestClient(app) as client:
        yield client


@pytest.fixture
def weather():
    return {
        "Temperature": 24.8,
        "Humidity": 86,
        "Wind_Speed": 18.4,
        "Cloud_Cover": 92,
        "Pressure": 1006,
    }
