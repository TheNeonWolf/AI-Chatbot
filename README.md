# AI Chatbot – PyTorch + FastAPI + Next.js

A web app around my own PyTorch intent-classification chatbot
(`ChatbotModel` / `ChatbotAssistant` in `main.py`). No external LLM or chatbot
service is used.

- **Model:** feedforward network (Bag of Words → 128 → 64 → intents), ReLU, dropout 0.5, NLTK tokenisation/lemmatisation, softmax confidence + threshold (0.65).
- **Backend:** FastAPI (`api/`), model loaded once at startup.
- **Frontend:** Next.js + React + TypeScript + Tailwind + Lucide (`frontend/`), chat history in `localStorage`.

## Local setup

### 1. Backend (http://localhost:8000)

```bash
python -m venv .venv && .venv\Scripts\activate   # Windows (use source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
python train.py            # one-time/manual: creates chatbot_model.pth
uvicorn api.app:app --reload --port 8000
```

Training is never run by the API. If `chatbot_model.pth` is missing the API
starts, `/api/health` reports `model_loaded: false` and `/api/chat` returns 503.
NLTK data (`punkt_tab`, `wordnet`) is downloaded on first use if missing.
Re-run `python train.py` whenever `intents.json` changes.

### 2. Frontend (http://localhost:3000)

```bash
cd frontend
copy .env.local.example .env.local     # cp on macOS/Linux
npm install
npm run dev
```

`NEXT_PUBLIC_API_URL` sets the backend URL (default `http://localhost:8000`).

## API

| Method | Path | Description |
| --- | --- | --- |
| POST | `/api/chat` | `{"message": "..."}` → `{response, intent, confidence, recognized, rejected_intent}` |
| GET | `/api/health` | `{status, model_loaded, intent_count, confidence_threshold}` |
| GET | `/api/intents` | Supported intents with example patterns |
| GET | `/api/model` | Static model description |

`confidence` is the model's softmax score. If it falls below the threshold the
fallback reply is returned with `recognized: false`, `intent: null`, the real
`confidence`, and the rejected top intent in `rejected_intent`. If the message
contains no known vocabulary the model isn't run and `confidence` is `null`.
Messages must be 1–500 characters. Errors return `{"detail": "..."}` without
stack traces.

`ChatbotAssistant.predict()` returns this metadata; `process_message()` still
returns just the reply text as before.

## Tests

```bash
python -m pytest tests -q                 # backend
cd frontend
npm run typecheck && npm test && npm run build
```

## Deployment

- **Railway (backend):** deploy the repo root; `Procfile` starts uvicorn. Commit `chatbot_model.pth` (or run `python train.py` in a build step). Set `CORS_ORIGINS=https://your-app.vercel.app`.
- **Vercel (frontend):** set the project root to `frontend` and `NEXT_PUBLIC_API_URL` to the Railway URL.

## Notes

- Suggested prompts map to real intents in `intents.json`.
- Confidence is not a guarantee of correctness.
