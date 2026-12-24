# Deployment Notes (JSON Extraction + Embedding Build)

This document covers the two operational steps used to prepare data for Qdrant:

1) **Extract JSON from PDFs using Gemini Vision**  
2) **Build embeddings and ingest into Qdrant (hybrid: dense + BM25)**

---

## Prerequisites

Set these environment variables before running any scripts:

```
export GOOGLE_API_KEY="YOUR_GEMINI_API_KEY"
export QDRANT_URL="https://<your-qdrant-endpoint>"   # or http://host:6333
```

Optional (if using Qdrant Cloud):
```
export QDRANT_API_KEY="YOUR_QDRANT_API_KEY"
```

Make sure you are inside the repo:
```
cd acme-paints-bot
source venv/bin/activate
```

---

## Step 1 — Extract JSON from PDFs (Gemini Vision)

This creates `data/extracted/<name>.json` files from large or image-heavy PDFs.

Script:
```
python scripts/extract_pdf_vision.py --pdf-file <path-to-pdf> --output <output-json>
```

Example:
```
python scripts/extract_pdf_vision.py \
  --pdf-file "/path/to/SPEAK ACMESALES 29-11 V2.pdf" \
  --output "data/extracted/speak_acmesales_full.json"
```

Notes:
- The script supports resume via `--start-page` and `--end-page`.
- Output JSON schema is compatible with `scripts/ingest_training_json.py`.

---

## Step 2 — Build Embeddings + Ingest into Qdrant

Use the provided orchestrator script:

```
bash scripts/build_embeddings.sh /path/to/pdfs [json_dir]
```

Default JSON directory is `data/extracted`.

Example:
```
export GOOGLE_API_KEY="..."
export QDRANT_URL="https://<your-qdrant-endpoint>"

bash scripts/build_embeddings.sh "/path/to/AcmeProductBotpdfs"
```

### What it does
- Rebuilds the Qdrant collection from PDFs using hybrid embeddings.
- Ingests product JSONs:
  - `data/extracted/product_brochure.json`
  - `data/extracted/prime_flipbook.json`
- Ingests training JSON:
  - `data/extracted/speak_acmesales_full.json`

### Optional flags (via env)
```
# Recreate the collection (default: 1)
RECREATE_COLLECTION=1

# Replace training document chunks (default: 0)
REPLACE_TRAINING=1

# Use a custom JSON directory
JSON_DIR="/path/to/extracted"
```

Example:
```
RECREATE_COLLECTION=1 REPLACE_TRAINING=1 \
bash scripts/build_embeddings.sh "/path/to/pdfs" "/path/to/extracted"
```

---

## Validation

Check Qdrant collection counts after ingestion:

```
python3 - <<'PY'
from qdrant_client import QdrantClient
client = QdrantClient(url="https://<your-qdrant-endpoint>", check_compatibility=False)
print(client.count("acme_paints_products").count)
PY
```

---

## Notes

- These scripts require outbound access to Gemini’s API (`generativelanguage.googleapis.com`).
- If Qdrant is remote and protected, ensure network access + API key are configured.
