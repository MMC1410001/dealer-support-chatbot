#!/bin/bash

echo "Starting Next.js frontend..."
echo "Frontend will be available at: http://localhost:3000"
echo ""

cd "$(dirname "$0")/frontend"

if [ ! -f ".env.local" ]; then
    echo "Warning: .env.local file not found. Copying from .env.local.example..."
    cp .env.local.example .env.local
    echo ""
fi

if [ ! -d "node_modules" ]; then
    echo "Installing dependencies..."
    npm install
    echo ""
fi

npm run dev
