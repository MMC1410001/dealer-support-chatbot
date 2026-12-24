#!/bin/bash
# Stop MongoDB server

if pgrep -x "mongod" > /dev/null; then
    echo "Stopping MongoDB..."
    pkill -x mongod
    echo "MongoDB stopped"
else
    echo "MongoDB is not running"
fi
