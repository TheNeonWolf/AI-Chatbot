"""Loading helpers around the existing ChatbotAssistant."""

import json
import logging
import os
import sys
from pathlib import Path

import nltk

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from main import ChatbotAssistant  # noqa: E402

logger = logging.getLogger("chatbot.api")

DEFAULT_INTENTS_PATH = ROOT_DIR / "intents.json"
DEFAULT_MODEL_PATH = ROOT_DIR / "chatbot_model.pth"

NLTK_RESOURCES = [
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("tokenizers/punkt", "punkt"),
    ("corpora/wordnet", "wordnet"),
    ("corpora/stopwords", "stopwords"),
]


def ensure_nltk_resources(download=True):
    """Make sure NLTK tokenizer/lemmatizer data is available."""
    for path, name in NLTK_RESOURCES:
        try:
            nltk.data.find(path)
        except LookupError:
            if download:
                try:
                    nltk.download(name, quiet=True)
                except Exception:
                    logger.warning("Could not download NLTK resource %s", name)


class StaleCheckpointError(RuntimeError):
    """The checkpoint does not match the current intents.json."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status
        self.message = message


def allow_stale_model():
    return os.environ.get("ALLOW_STALE_MODEL", "").lower() in ("1", "true", "yes")


def load_chatbot(
    intents_path=DEFAULT_INTENTS_PATH,
    model_path=DEFAULT_MODEL_PATH,
    allow_stale=None,
):
    """Create a ChatbotAssistant and load the trained checkpoint (no training).

    If intents.json changed after the checkpoint was trained (or the
    checkpoint has no metadata) loading is refused with a clear message,
    unless ALLOW_STALE_MODEL=1 is set. Retrain manually with `python train.py`.
    """
    if allow_stale is None:
        allow_stale = allow_stale_model()

    ensure_nltk_resources()
    assistant = ChatbotAssistant(str(intents_path))
    assistant.load_model(str(model_path))

    if assistant.checkpoint_status != "fresh":
        if not allow_stale:
            raise StaleCheckpointError(
                assistant.checkpoint_status, assistant.checkpoint_message
            )
        logger.warning(
            "Serving a %s model (ALLOW_STALE_MODEL is set): %s",
            assistant.checkpoint_status,
            assistant.checkpoint_message,
        )
    return assistant


def load_intent_examples(intents_path=DEFAULT_INTENTS_PATH):
    """Return {tag: [patterns]} from intents.json (used for suggested prompts)."""
    if not os.path.isfile(intents_path):
        return {}
    with open(intents_path, "r", encoding="utf-8") as file:
        data = json.load(file)
    return {
        item["tag"]: list(item.get("patterns", []))
        for item in data.get("intents", [])
        if isinstance(item.get("tag"), str)
    }

