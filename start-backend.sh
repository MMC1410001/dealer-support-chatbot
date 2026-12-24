#!/bin/bash

echo "Starting FastAPI backend..."
echo "API will be available at: http://localhost:8000"
echo "API docs will be available at: http://localhost:8000/docs"
echo ""

cd "$(dirname "$0")"

if [ ! -f ".env" ]; then
    echo "Warning: .env file not found. Copy .env.example to .env and configure it."
    echo ""
fi

export PYTHONPATH="${PYTHONPATH}:$(pwd)"

cd backend
python3 -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
