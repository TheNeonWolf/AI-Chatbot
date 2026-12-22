"""API tests using a stub chatbot (no model file needed) plus the real model if present."""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api.app import create_app  # noqa: E402
from api.service import DEFAULT_MODEL_PATH  # noqa: E402


class StubBot:
    model = object()
    intents = ["greeting", "machine_learning"]
    vocabulary = ["hello", "machine", "learning"]
    confidence_threshold = 0.65

    def predict(self, message):
        text = message.lower()
        if "boom" in text:
            raise RuntimeError("secret internal detail")
        if "machine" in text:
            return {
                "predicted_intent": "machine_learning",
                "confidence": 0.87,
                "recognized": True,
                "response": "ML is a branch of AI.",
            }
        if "maybe" in text:
            return {
                "predicted_intent": "greeting",
                "confidence": 0.4,
                "recognized": False,
                "response": "fallback",
            }
        return {
            "predicted_intent": None,
            "confidence": None,
            "recognized": False,
            "response": "fallback",
        }


@pytest.fixture()
def client():
    app = create_app(
        chatbot_loader=lambda: StubBot(),
        intent_examples_loader=lambda: {"greeting": ["Hi"]},
    )
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["intent_count"] == 2


def test_intents(client):
    body = client.get("/api/intents").json()
    assert body["count"] == 2
    assert body["intents"][0] == {"tag": "greeting", "examples": ["Hi"]}


def test_chat_supported(client):
    r = client.post("/api/chat", json={"message": "What is machine learning?"})
    assert r.status_code == 200
    assert r.json() == {
        "response": "ML is a branch of AI.",
        "intent": "machine_learning",
        "confidence": 0.87,
        "recognized": True,
        "rejected_intent": None,
    }


def test_chat_unsupported(client):
    body = client.post("/api/chat", json={"message": "zzz"}).json()
    assert body["recognized"] is False
    assert body["intent"] is None
    assert body["confidence"] is None
    assert body["response"] == "fallback"


def test_chat_low_confidence_keeps_confidence(client):
    body = client.post("/api/chat", json={"message": "maybe"}).json()
    assert body["recognized"] is False
    assert body["intent"] is None
    assert body["confidence"] == 0.4
    assert body["rejected_intent"] == "greeting"


@pytest.mark.parametrize("payload", [{"message": ""}, {"message": "   "}])
def test_chat_empty(client, payload):
    r = client.post("/api/chat", json=payload)
    assert r.status_code == 422
    assert "empty" in r.json()["detail"].lower()


@pytest.mark.parametrize(
    "payload", [{}, {"message": 5}, {"msg": "hi"}, {"message": None}]
)
def test_chat_invalid_payload(client, payload):
    assert client.post("/api/chat", json=payload).status_code == 422


def test_chat_malformed_json(client):
    r = client.post(
        "/api/chat", content="{bad", headers={"Content-Type": "application/json"}
    )
    assert r.status_code == 422


def test_chat_too_long(client):
    assert client.post("/api/chat", json={"message": "a" * 501}).status_code == 422


def test_internal_error_hides_details(client):
    r = client.post("/api/chat", json={"message": "boom"})
    assert r.status_code == 500
    assert "secret" not in r.text
    assert "Traceback" not in r.text


def test_model_unavailable():
    def failing():
        raise FileNotFoundError("missing")

    app = create_app(chatbot_loader=failing, intent_examples_loader=lambda: {})
    with TestClient(app) as c:
        assert c.get("/api/health").json()["model_loaded"] is False
        assert c.post("/api/chat", json={"message": "hi"}).status_code == 503
        assert c.get("/api/intents").status_code == 503


def test_stale_model_refused_with_clear_message():
    from api.service import StaleCheckpointError

    def stale():
        raise StaleCheckpointError(
            "stale", "intents.json has changed. Run `python train.py`."
        )

    app = create_app(chatbot_loader=stale, intent_examples_loader=lambda: {})
    with TestClient(app) as c:
        health = c.get("/api/health").json()
        assert health["model_loaded"] is False
        assert health["model_status"] == "stale"
        assert "python train.py" in health["detail"]
        r = c.post("/api/chat", json={"message": "hi"})
        assert r.status_code == 503
        assert "python train.py" in r.json()["detail"]


def test_cors_localhost_3000(client):
    r = client.options(
        "/api/chat",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert r.headers["access-control-allow-origin"] == "http://localhost:3000"


@pytest.mark.skipif(
    not Path(DEFAULT_MODEL_PATH).exists(), reason="chatbot_model.pth not trained"
)
def test_real_model_end_to_end():
    with TestClient(create_app()) as c:
        assert c.get("/api/health").json()["model_loaded"] is True
        body = c.post("/api/chat", json={"message": "What is machine learning?"}).json()
        assert body["intent"] == "machine_learning_basics"
        assert 0 < body["confidence"] <= 1
        out = c.post("/api/chat", json={"message": "qwertyuiop"}).json()
        assert out["recognized"] is False and out["intent"] is None

