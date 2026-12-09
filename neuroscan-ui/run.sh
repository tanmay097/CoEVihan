#!/bin/sh
# Start the NeuroScan UI. Uses the Tran10 backend in ../Tran10 (override with TRAN10_DIR).
cd "$(dirname "$0")"
export TF_USE_LEGACY_KERAS=1
exec ./.venv/bin/python server.py
