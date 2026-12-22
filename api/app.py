"""FastAPI application exposing the PyTorch ChatbotAssistant."""

import logging
import os
from contextlib import asynccontextmanager
from typing import Callable, List, Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, field_validator

from api.service import (
    StaleCheckpointError,
    load_chatbot,
    load_intent_examples,
)

logger = logging.getLogger("chatbot.api")

MAX_MESSAGE_LENGTH = 500
MODEL_PARAMS = {
    "model": "Feedforward Neural Network",
    "framework": "PyTorch",
    "input_representation": "Bag of Words",
    "nlp": "NLTK",
    "hidden_layers": [128, 64],
    "activation": "ReLU",
    "dropout": 0.5,
}


class ChatRequest(BaseModel):
    message: str

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Message must not be empty.")
        if len(value) > MAX_MESSAGE_LENGTH:
            raise ValueError(
                f"Message must be at most {MAX_MESSAGE_LENGTH} characters."
            )
        return value


class ChatResponse(BaseModel):
    response: str
    intent: Optional[str] = None
    confidence: Optional[float] = None
    recognized: bool
    # Top predicted intent even when rejected by the confidence threshold
    # (debugging aid; `intent` stays null for rejected predictions).
    rejected_intent: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    intent_count: int = 0
    confidence_threshold: Optional[float] = None
    # fresh | stale | unknown | missing | error
    model_status: str = "fresh"
    detail: Optional[str] = None


class IntentInfo(BaseModel):
    tag: str
    examples: List[str]


class IntentsResponse(BaseModel):
    count: int
    intents: List[IntentInfo]


def _allowed_origins() -> List[str]:
    configured = os.environ.get("CORS_ORIGINS", "")
    origins = ["http://localhost:3000", "http://127.0.0.1:3000"]
    origins += [o.strip() for o in configured.split(",") if o.strip()]
    return origins


def create_app(
    chatbot_loader: Optional[Callable[[], object]] = None,
    intent_examples_loader: Optional[Callable[[], dict]] = None,
) -> FastAPI:
    """Application factory. Loaders are injectable for testing."""
    chatbot_loader = chatbot_loader or load_chatbot
    intent_examples_loader = intent_examples_loader or load_intent_examples

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.chatbot = None
        app.state.intent_examples = {}
        app.state.load_error = None  # (model_status, message)
        try:
            app.state.chatbot = chatbot_loader()
            logger.info("Chatbot model loaded.")
        except StaleCheckpointError as exc:
            app.state.load_error = (exc.status, exc.message)
            logger.error(
                "Refusing to serve a %s model: %s", exc.status, exc.message
            )
        except FileNotFoundError:
            app.state.load_error = (
                "missing",
                "No trained model found. Run `python train.py` first.",
            )
            logger.error(app.state.load_error[1])
        except Exception:
            app.state.load_error = (
                "error",
                "The model could not be loaded. Check the server logs.",
            )
            logger.exception(
                "Could not load chatbot model. Run `python train.py` first."
            )
        try:
            app.state.intent_examples = intent_examples_loader()
        except Exception:
            logger.exception("Could not load intent examples.")
        yield

    app = FastAPI(title="AI Chatbot API", version="1.0.0", lifespan=lifespan)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=_allowed_origins(),
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError):
        messages = []
        for err in exc.errors():
            loc = ".".join(str(p) for p in err.get("loc", []) if p != "body")
            msg = str(err.get("msg", "Invalid value")).removeprefix("Value error, ")
            messages.append(f"{loc}: {msg}" if loc else msg)
        return JSONResponse(
            status_code=422,
            content={"detail": "; ".join(messages) or "Invalid request."},
        )

    @app.exception_handler(Exception)
    async def unhandled_handler(request: Request, exc: Exception):
        logger.exception("Unhandled error", exc_info=exc)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error."},
        )

    @app.get("/api/health", response_model=HealthResponse)
    async def health(request: Request):
        bot = request.app.state.chatbot
        loaded = bot is not None and getattr(bot, "model", None) is not None
        error = getattr(request.app.state, "load_error", None)
        if loaded:
            model_status = getattr(bot, "checkpoint_status", "fresh")
            detail = getattr(bot, "checkpoint_message", None)
            if model_status == "fresh":
                detail = None
        else:
            model_status, detail = error or ("error", "Model is not loaded.")
        return HealthResponse(
            status="ok",
            model_loaded=loaded,
            intent_count=len(bot.intents) if loaded else 0,
            confidence_threshold=bot.confidence_threshold if loaded else None,
            model_status=model_status,
            detail=detail,
        )

    @app.get("/api/intents", response_model=IntentsResponse)
    async def intents(request: Request):
        bot = request.app.state.chatbot
        if bot is None:
            return JSONResponse(
                status_code=503, content={"detail": "Model is not loaded."}
            )
        examples = request.app.state.intent_examples
        items = [
            IntentInfo(tag=tag, examples=examples.get(tag, [])[:5])
            for tag in bot.intents
        ]
        return IntentsResponse(count=len(items), intents=items)

    @app.get("/api/model")
    async def model_info(request: Request):
        bot = request.app.state.chatbot
        info = dict(MODEL_PARAMS)
        info["model_loaded"] = bot is not None
        info["intent_count"] = len(bot.intents) if bot else 0
        info["vocabulary_size"] = len(bot.vocabulary) if bot else 0
        info["confidence_threshold"] = bot.confidence_threshold if bot else None
        return info

    # Plain `def` -> FastAPI runs it in a threadpool (inference is blocking).
    @app.post("/api/chat", response_model=ChatResponse)
    def chat(payload: ChatRequest, request: Request):
        bot = request.app.state.chatbot
        if bot is None:
            error = getattr(request.app.state, "load_error", None)
            return JSONResponse(
                status_code=503,
                content={
                    "detail": error[1]
                    if error
                    else "The chatbot model is not available."
                },
            )
        try:
            result = bot.predict(payload.message)
        except Exception:
            logger.exception("Prediction failed")
            return JSONResponse(
                status_code=500,
                content={"detail": "Failed to process the message."},
            )

        recognized = bool(result["recognized"])
        predicted = result.get("predicted_intent")
        return ChatResponse(
            response=result["response"],
            intent=predicted if recognized else None,
            confidence=result.get("confidence"),
            recognized=recognized,
            rejected_intent=None if recognized else predicted,
        )

    return app


app = create_app()

