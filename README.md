# Sentiment Classifier API

A small FastAPI service that classifies the sentiment of text using a
**pretrained** Hugging Face transformers pipeline — no training required. It
exposes a JSON API, an interactive Swagger UI, and a minimal single-page web
frontend served by FastAPI itself.

## Model

- **Model:** [`distilbert-base-uncased-finetuned-sst-2-english`](https://huggingface.co/distilbert-base-uncased-finetuned-sst-2-english)
- **Task:** Binary sentiment classification (`POSITIVE` / `NEGATIVE`) via the
  `transformers` `"sentiment-analysis"` pipeline.
- **Why this model:** It's a distilled BERT fine-tuned on SST-2, so it's small,
  fast on CPU, and a well-known default for English sentiment demos.

You can swap the model without changing code by setting the `MODEL_NAME`
environment variable to any HF sequence-classification model, e.g.
`MODEL_NAME=cardiffnlp/twitter-roberta-base-sentiment-latest`.

## Project layout

```
sentiment-classifier-api/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI app, routes, middleware, error handlers
│   ├── classifier.py    # Lazy-loaded, cached HF pipeline wrapper
│   └── schemas.py       # Pydantic request/response models + validation
├── static/
│   └── index.html       # Single-page HTML+JS frontend
├── Dockerfile
├── .dockerignore
├── .gitignore
├── requirements.txt
└── README.md
```

## Endpoints

| Method | Path             | Description                                   |
|--------|------------------|-----------------------------------------------|
| GET    | `/`              | Single-page web frontend                      |
| GET    | `/health`        | Health check + whether the model is loaded    |
| GET    | `/docs`          | Interactive Swagger UI                        |
| POST   | `/analyze`       | Classify a single text                        |
| POST   | `/analyze/batch` | Classify a list of texts                      |

### Validation & errors

- `text` must be non-empty and non-whitespace, max **5,000** characters.
- `/analyze/batch` accepts **1–100** texts; each is validated individually.
- Invalid input returns **HTTP 422** with a descriptive `detail` payload.
- Unhandled server errors return **HTTP 500** without leaking stack traces.
- Every request is logged (method, path, status, latency) with a short
  `X-Request-ID` returned in the response headers.

## Run locally

Requires Python 3.9+ (3.11 recommended).

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start the server (the model downloads on first run, then is cached)
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Then open:

- Web UI: <http://localhost:8000/>
- Swagger docs: <http://localhost:8000/docs>

> First startup downloads the model (~250 MB) into the Hugging Face cache.
> Subsequent starts reuse the cache and are fast.

## Run with Docker

The image **pre-downloads the model at build time**, so the container starts
quickly and runs without network access.

```bash
# Build
docker build -t sentiment-classifier-api .

# Run
docker run --rm -p 8000:8000 sentiment-classifier-api
```

Open <http://localhost:8000/>.

To use a different model at build time:

```bash
docker build --build-arg MODEL_NAME=... -t sentiment-classifier-api .
```

(Or set `MODEL_NAME` via `-e` at runtime if the model is already cached.)

## Example requests

### Single text

```bash
curl -s -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "I absolutely loved this movie!"}'
```

```json
{
  "text": "I absolutely loved this movie!",
  "label": "POSITIVE",
  "score": 0.9998
}
```

### Batch

```bash
curl -s -X POST http://localhost:8000/analyze/batch \
  -H "Content-Type: application/json" \
  -d '{"texts": ["I love it", "This is terrible", "It was okay"]}'
```

```json
{
  "results": [
    {"text": "I love it",        "label": "POSITIVE", "score": 0.9997},
    {"text": "This is terrible",  "label": "NEGATIVE", "score": 0.9995},
    {"text": "It was okay",       "label": "POSITIVE", "score": 0.9998}
  ]
}
```

### Validation error example

```bash
curl -s -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "   "}'
```

Returns HTTP `422` with a message that the text must not be empty.

### Health check

```bash
curl -s http://localhost:8000/health
```

```json
{"status": "ok", "model": "distilbert-base-uncased-finetuned-sst-2-english", "model_loaded": true}
```

## Configuration

| Variable     | Default                                              | Description                          |
|--------------|------------------------------------------------------|--------------------------------------|
| `MODEL_NAME` | `distilbert-base-uncased-finetuned-sst-2-english`    | Hugging Face model to load           |
| `HF_HOME`    | (system default; `/models` in Docker)                | Hugging Face cache location          |

## License

Provided as-is for demonstration and portfolio purposes. The underlying model
is subject to its own license on the Hugging Face Hub.
