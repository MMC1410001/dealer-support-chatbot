<p align="center">
  <img src="app/assets/acme-paints-paints-seeklogo.png" alt="Acme Paints" width="220" />
</p>

<h1 align="center">Acme Paints Product Bot</h1>
<p align="center">Production-ready RAG assistant for Acme Paints product knowledge.</p>

---

## 🚀 New Full-Stack Architecture Available!

This project has been converted to a production-ready full-stack application:

- **Backend**: FastAPI REST API
- **Frontend**: Next.js with TypeScript and Tailwind CSS
- **Business Logic**: Unchanged (LangGraph agentic RAG in `/src`)

**👉 See [README_FULLSTACK.md](README_FULLSTACK.md) for the new architecture and setup instructions.**

**👉 See [MIGRATION_GUIDE.md](MIGRATION_GUIDE.md) for migration details.**

The original Streamlit app is still available at `app/streamlit_app.py`.

---

## Table of contents
- Overview
- Features
- Architecture
- Tech stack
- Quick start
- Configuration
- Build embeddings
- Generate JSON from PDFs
- Docker
- Troubleshooting
- Repo structure

## Overview
This repo contains a retrieval-augmented generation (RAG) app that answers
product questions using Acme Paints brochures, PIS, warranty, and training docs.

## Features
- Streamlit UI for internal and dealer personas
- Hybrid retrieval (semantic + keyword) with Qdrant
- Gemini embeddings and response generation
- MongoDB-backed session memory and analytics

## Architecture
```
User (Streamlit UI)
      |
      v
  Agent Router (intent, product detection)
      |
      v
 Retrieval Layer (hybrid search)
      |                     |
      |                     +--> Qdrant (vectors + payload filters)
      |
      +--> Context chunks (docs)
      |
      v
 LLM Generation (Gemini)
      |
      v
 Response + Sources
      |
      +--> MongoDB (sessions, feedback, analytics)
```

Data flow (ingestion):
```
PDFs / JSON
   |
   v
scripts/ingest_*  -> chunk + embed -> Qdrant collection
```

## Tech stack
- Python 3.11+
- Streamlit
- Gemini (embeddings + LLM)
- Qdrant (vector DB)
- MongoDB (sessions)

## Quick start (local dev)

### 1) Create and activate venv
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2) Install dependencies
```bash
pip install -r requirements.txt
```

### 3) Configure environment
Create a `.env` file in repo root:
```bash
GOOGLE_API_KEY=your_gemini_api_key

# Qdrant (cloud or self-hosted)

> **Sanitised reference implementation.** This is a public copy of a private client project. Client, product and people names, hosts, keys and all data are replaced with made-up values; no client data, screenshots or source files are included. Git history starts fresh.

QDRANT_URL=https://your-qdrant-host:6333
QDRANT_API_KEY=your_qdrant_api_key
QDRANT_COLLECTION_NAME=acme_paints_products

# MongoDB (Atlas or local)
MONGODB_URI=mongodb+srv://<user>:<pass>@<cluster>.mongodb.net/
MONGODB_DB=acme_paints
```

If QDRANT_URL is empty, the app falls back to local Qdrant storage
at data/qdrant_db.

### 4) Run the app
```bash
streamlit run app/streamlit_app.py
```

## Configuration
Important env vars:
- GOOGLE_API_KEY: Gemini API key
- QDRANT_URL: Qdrant cloud or self-hosted URL
- QDRANT_API_KEY: Qdrant API key (if required)
- QDRANT_COLLECTION_NAME: active collection name
- MONGODB_URI / MONGODB_DB: session store

## Build embeddings

### One-shot script (recommended)
```bash
./scripts/build_embeddings.sh /path/to/pdfs
```

Optional flags:
```bash
# recreate Qdrant collection
RECREATE_COLLECTION=1 ./scripts/build_embeddings.sh /path/to/pdfs

# replace training doc in Qdrant
REPLACE_TRAINING=1 ./scripts/build_embeddings.sh /path/to/pdfs
```

### Manual steps
```bash
# 1) Ingest PDFs (hybrid embeddings)
python3 scripts/ingest_hybrid.py --pdf-dir /path/to/pdfs --recreate

# 2) Ingest product JSONs
python3 scripts/ingest_json.py --json-file data/extracted/product_brochure.json
python3 scripts/ingest_json.py --json-file data/extracted/prime_flipbook.json

# 3) Ingest training JSON
python3 scripts/ingest_training_json.py --json-file data/extracted/speak_acmesales_full.json --replace
```

## Generate JSON from large PDFs (vision extractor)
For training decks or image-heavy PDFs:
```bash
python3 scripts/extract_pdf_vision.py --pdf-file /path/to/training.pdf --output data/extracted/speak_acmesales_full.json
```

## Docker (for GCP / deployment)
```bash
docker-compose up --build -d
```

- App runs on port 8080 inside the container.
- Make sure .env is present and includes API keys.

See docs/DEPLOYMENT.md for the full deployment checklist.

## Troubleshooting
- Do not commit .env or any real keys.
- Qdrant Cloud may require payload indexes for filters (created during ingestion).
- If you see DNS errors like nodename nor servname provided, check your network/VPN.

## Repo structure
```
app/
  streamlit_app.py          # Streamlit entry point

src/
  agent/                    # Orchestration, routing, state machine
  config/                   # Settings + env loading
  generation/               # LLM prompts + response generation
  ingestion/                # Indexer helpers
  retrieval/                # Hybrid + semantic search
  storage/                  # MongoDB session store

scripts/
  build_embeddings.sh        # End-to-end embeddings build
  ingest_hybrid.py           # PDF ingestion (hybrid)
  ingest_json.py             # Product JSON ingestion
  ingest_training_json.py    # Training JSON ingestion
  extract_pdf_vision.py      # Large PDF to JSON (vision)

data/
  extracted/                 # JSON outputs from extraction
  qdrant_db/                 # Local Qdrant storage (if used)

docs/
  DEPLOYMENT.md              # Deploy runbook

Dockerfile
docker-compose.yml
requirements.txt
requirements-prod.txt
```
