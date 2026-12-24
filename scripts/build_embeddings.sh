#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

PDF_DIR="${1:-}"
JSON_DIR="${2:-"$REPO_ROOT/data/extracted"}"

RECREATE_COLLECTION="${RECREATE_COLLECTION:-1}"
REPLACE_TRAINING="${REPLACE_TRAINING:-0}"

if [[ -z "$PDF_DIR" ]]; then
  echo "Usage: $0 /path/to/pdfs [json_dir]"
  exit 1
fi

if [[ ! -d "$PDF_DIR" ]]; then
  echo "PDF directory not found: $PDF_DIR"
  exit 1
fi

if [[ -z "${GOOGLE_API_KEY:-}" ]]; then
  echo "GOOGLE_API_KEY is not set."
  exit 1
fi

if [[ -z "${QDRANT_URL:-}" ]]; then
  echo "QDRANT_URL is not set (remote Qdrant required)."
  exit 1
fi

echo "Repo: $REPO_ROOT"
echo "PDF dir: $PDF_DIR"
echo "JSON dir: $JSON_DIR"
echo "Qdrant URL: $QDRANT_URL"
echo "Recreate collection: $RECREATE_COLLECTION"
echo "Replace training doc: $REPLACE_TRAINING"

echo "Step 1/3: Ingest PDFs with hybrid embeddings..."
if [[ "$RECREATE_COLLECTION" == "1" ]]; then
  python3 "$REPO_ROOT/scripts/ingest_hybrid.py" --pdf-dir "$PDF_DIR" --recreate
else
  python3 "$REPO_ROOT/scripts/ingest_hybrid.py" --pdf-dir "$PDF_DIR"
fi

echo "Step 2/3: Ingest product JSON files..."
for f in "product_brochure.json" "prime_flipbook.json"; do
  if [[ -f "$JSON_DIR/$f" ]]; then
    python3 "$REPO_ROOT/scripts/ingest_json.py" --json-file "$JSON_DIR/$f"
  else
    echo "Warning: JSON not found, skipping: $JSON_DIR/$f"
  fi
done

echo "Step 3/3: Ingest training JSON..."
TRAINING_JSON="$JSON_DIR/speak_acmesales_full.json"
if [[ -f "$TRAINING_JSON" ]]; then
  if [[ "$REPLACE_TRAINING" == "1" ]]; then
    python3 "$REPO_ROOT/scripts/ingest_training_json.py" --json-file "$TRAINING_JSON" --replace
  else
    python3 "$REPO_ROOT/scripts/ingest_training_json.py" --json-file "$TRAINING_JSON"
  fi
else
  echo "Warning: Training JSON not found, skipping: $TRAINING_JSON"
fi

echo "Done."
