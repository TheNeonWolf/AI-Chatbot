"""Tests for ChatbotModel / ChatbotAssistant. Trains a tiny model in a temp dir."""

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api.service import ensure_nltk_resources  # noqa: E402
from main import ChatbotAssistant, ChatbotModel  # noqa: E402

INTENTS = {
    "intents": [
        {
            "tag": "greeting",
            "patterns": ["Hello", "Hi there", "Good morning"],
            "responses": ["Hello!"],
        },
        {
            "tag": "machine_learning",
            "patterns": [
                "What is machine learning?",
                "Explain machine learning",
                "Define machine learning",
            ],
            "responses": ["ML is a branch of AI."],
        },
        {
            "tag": "pytorch",
            "patterns": ["What is PyTorch?", "How does PyTorch work?"],
            "responses": ["PyTorch is a deep learning framework."],
        },
    ]
}


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    ensure_nltk_resources()
    tmp = tmp_path_factory.mktemp("model")
    intents_path = tmp / "intents.json"
    intents_path.write_text(json.dumps(INTENTS), encoding="utf-8")
    torch.manual_seed(0)
    bot = ChatbotAssistant(str(intents_path))
    bot.parse_intents()
    bot.prepare_data()
    bot.train_model(batch_size=4, lr=0.01, epochs=150)
    model_path = tmp / "model.pth"
    bot.save_model(str(model_path))
    return intents_path, model_path


@pytest.fixture()
def bot(trained):
    intents_path, model_path = trained
    assistant = ChatbotAssistant(str(intents_path))
    assistant.load_model(str(model_path))
    return assistant


def test_architecture():
    model = ChatbotModel(10, 4)
    assert model.fc1.out_features == 128
    assert model.fc2.out_features == 64
    assert model.fc3.out_features == 4
    assert model.dropout.p == 0.5


def test_model_loading(bot):
    assert bot.model is not None
    assert not bot.model.training
    assert bot.intents == ["greeting", "machine_learning", "pytorch"]


def test_load_missing_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError):
        ChatbotAssistant("x.json").load_model(str(tmp_path / "nope.pth"))


def test_supported_intent_prediction(bot):
    result = bot.predict("What is machine learning?")
    assert result["predicted_intent"] == "machine_learning"
    assert result["recognized"] is True
    assert 0 < result["confidence"] <= 1
    assert result["response"] == "ML is a branch of AI."


def test_process_message_compatible(bot):
    assert bot.process_message("Hello") == "Hello!"


def test_unknown_vocabulary_falls_back(bot):
    result = bot.predict("zxqv blorp")
    assert result["recognized"] is False
    assert result["confidence"] is None
    assert result["response"] == bot.fallback_response
    assert bot.process_message("zxqv blorp") == bot.fallback_response


def test_empty_message_falls_back(bot):
    assert bot.predict("   ")["response"] == bot.fallback_response


def test_threshold_rejection_preserves_confidence(bot):
    bot.confidence_threshold = 1.0
    result = bot.predict("What is machine learning?")
    if not result["recognized"]:
        assert result["confidence"] is not None
        assert result["predicted_intent"] is not None
        assert result["response"] == bot.fallback_response


def test_function_mapping_used(trained):
    intents_path, model_path = trained
    assistant = ChatbotAssistant(
        str(intents_path), function_mappings={"greeting": lambda: "mapped"}
    )
    assistant.load_model(str(model_path))
    assert assistant.process_message("Hello") == "mapped"


def test_invalid_inputs(bot):
    with pytest.raises(TypeError):
        bot.predict(123)
    with pytest.raises(ValueError):
        ChatbotAssistant("x.json", confidence_threshold=2)
    with pytest.raises(RuntimeError):
        ChatbotAssistant("x.json").predict("hi")

