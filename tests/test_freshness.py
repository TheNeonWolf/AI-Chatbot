"""Checkpoint freshness and preprocessing consistency tests."""

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api.service import (  # noqa: E402
    StaleCheckpointError,
    ensure_nltk_resources,
    load_chatbot,
)
from main import ChatbotAssistant  # noqa: E402

INTENTS = {
    "intents": [
        {"tag": "greeting", "patterns": ["Hello", "Hi there"], "responses": ["Hello!"]},
        {
            "tag": "ml",
            "patterns": ["What is machine learning?", "Explain machine learning"],
            "responses": ["ML is AI."],
        },
    ]
}


def train(tmp_path, **kwargs):
    ensure_nltk_resources()
    intents_path = tmp_path / "intents.json"
    intents_path.write_text(json.dumps(INTENTS), encoding="utf-8")
    torch.manual_seed(0)
    bot = ChatbotAssistant(str(intents_path), **kwargs)
    bot.parse_intents()
    bot.prepare_data()
    bot.train_model(batch_size=2, lr=0.01, epochs=60)
    model_path = tmp_path / "m.pth"
    bot.save_model(str(model_path))
    return intents_path, model_path


def test_checkpoint_stores_metadata(tmp_path):
    intents_path, model_path = train(tmp_path)
    ckpt = torch.load(model_path, weights_only=True)
    meta = ckpt["metadata"]
    assert meta["intent_tags"] == ["greeting", "ml"]
    assert meta["intents_hash"] == ChatbotAssistant.compute_intents_hash(intents_path)
    assert "trained_at" in meta


def test_fresh_checkpoint(tmp_path):
    intents_path, model_path = train(tmp_path)
    bot = ChatbotAssistant(str(intents_path))
    bot.load_model(str(model_path))
    assert bot.checkpoint_status == "fresh"
    assert load_chatbot(intents_path, model_path).checkpoint_status == "fresh"


def test_hash_ignores_formatting(tmp_path):
    intents_path, model_path = train(tmp_path)
    intents_path.write_text(json.dumps(INTENTS, indent=4) + "\r\n", encoding="utf-8")
    bot = ChatbotAssistant(str(intents_path))
    bot.load_model(str(model_path))
    assert bot.checkpoint_status == "fresh"


def test_stale_checkpoint_detected_and_refused(tmp_path):
    intents_path, model_path = train(tmp_path)
    changed = json.loads(json.dumps(INTENTS))
    changed["intents"][0]["patterns"].append("Hey")
    intents_path.write_text(json.dumps(changed), encoding="utf-8")

    bot = ChatbotAssistant(str(intents_path))
    bot.load_model(str(model_path))
    assert bot.checkpoint_status == "stale"
    assert "python train.py" in bot.checkpoint_message

    with pytest.raises(StaleCheckpointError) as err:
        load_chatbot(intents_path, model_path, allow_stale=False)
    assert "python train.py" in err.value.message
    # Explicit opt-in still allows it (with a logged warning).
    assert load_chatbot(intents_path, model_path, allow_stale=True) is not None


def test_legacy_checkpoint_without_metadata_is_unknown(tmp_path):
    intents_path, model_path = train(tmp_path)
    ckpt = torch.load(model_path, weights_only=True)
    del ckpt["metadata"]
    torch.save(ckpt, model_path)
    bot = ChatbotAssistant(str(intents_path))
    bot.load_model(str(model_path))
    assert bot.checkpoint_status == "unknown"
    with pytest.raises(StaleCheckpointError):
        load_chatbot(intents_path, model_path, allow_stale=False)


def test_preprocessing_saved_and_restored(tmp_path):
    intents_path, model_path = train(
        tmp_path, remove_punctuation=True, remove_stop_words=True
    )
    bot = ChatbotAssistant(str(intents_path))  # defaults differ from training
    bot.load_model(str(model_path))
    assert bot.remove_punctuation and bot.remove_stop_words
    assert "?" not in bot.vocabulary
    assert "the" not in bot.vocabulary


def test_stop_word_removal_keeps_negations():
    bot = ChatbotAssistant("x.json", remove_punctuation=True, remove_stop_words=True)
    words = bot.preprocess("Why is this code not working?")
    assert "not" in words and "why" in words
    assert "is" not in words and "?" not in words


def test_punctuation_only_message_is_rejected(tmp_path):
    intents_path, model_path = train(tmp_path)
    bot = ChatbotAssistant(str(intents_path))
    bot.load_model(str(model_path))
    result = bot.predict("???")
    assert result["recognized"] is False
    assert result["confidence"] is None
