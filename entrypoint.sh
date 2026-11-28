#!/bin/bash
set -e

# Render injects the assigned listening port into $PORT; fallback to 8501 for local Docker
PORT="${PORT:-8501}"

echo "============================================================"
echo "PW-Annotator: Launching Streamlit on 0.0.0.0:${PORT}"
echo "============================================================"

# Ensure runtime directories exist with appropriate permissions
mkdir -p /app/build/temp_uploads /app/output

exec streamlit run app.py \
    --server.port="${PORT}" \
    --server.address=0.0.0.0 \
    --server.headless=true \
    --browser.gatherUsageStats=false
