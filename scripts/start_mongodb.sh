#!/bin/bash
# Start MongoDB server for Acme Paints Product Bot

MONGO_HOME="$HOME/mongodb"
MONGO_BIN="$MONGO_HOME/mongodb-macos-aarch64-8.0.4/bin"
DATA_DIR="$MONGO_HOME/data"
LOG_DIR="$MONGO_HOME/logs"

# Create directories if they don't exist
mkdir -p "$DATA_DIR"
mkdir -p "$LOG_DIR"

# Check if MongoDB is already running
if pgrep -x "mongod" > /dev/null; then
    echo "MongoDB is already running"
    exit 0
fi

# Start MongoDB
echo "Starting MongoDB..."
"$MONGO_BIN/mongod" --dbpath "$DATA_DIR" --logpath "$LOG_DIR/mongod.log" --fork

if [ $? -eq 0 ]; then
    echo "MongoDB started successfully"
    echo "Connect via MongoDB Compass: mongodb://localhost:27017"
    echo "Database: acme_paints"
else
    echo "Failed to start MongoDB"
    exit 1
fi
