#!/usr/bin/env bash
echo "==============================================================="
echo "  Starting RoadTwin-GAN (Frontend + Backend) ..."
echo "==============================================================="
cd "$(dirname "$0")"

if [ -f "backend/.venv/bin/python" ]; then
    backend/.venv/bin/python run.py
else
    python3 run.py
fi
