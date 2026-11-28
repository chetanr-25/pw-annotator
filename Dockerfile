# ==============================================================================
# PW-Annotator: Production Dockerfile for Render Deployment
# ==============================================================================

FROM python:3.11-slim

# Prevent Python from writing .pyc files and enable unbuffered output
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    PORT=8501 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

# Install system dependencies:
# - ffmpeg & ffprobe: required for audio extraction, duration inspection, and video muxing
# - libcairo2-dev & pkg-config: required for pycairo vector stroke rendering
# - build-essential & python3-dev: required for C-extension wheel building
# - libgl1 & libglib2.0-0: required for OpenCV image processing
# - curl: required for container healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libcairo2-dev \
    pkg-config \
    build-essential \
    python3-dev \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python packages
# Use PyTorch CPU index to avoid multi-gigabyte CUDA bloat
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# Pre-download Whisper small and EasyOCR English models into the image
# This eliminates cold-start model download delays on Render
RUN python3 -c "import easyocr; easyocr.Reader(['en'], gpu=False)" && \
    python3 -c "from faster_whisper import WhisperModel; WhisperModel('small', device='cpu', compute_type='int8')"

# Copy application source, configs, and baseline demo assets
COPY app.py /app/app.py
COPY .env.example /app/.env.example
COPY src/ /app/src/
COPY inputs/ /app/inputs/
COPY build/annotations.json /app/build/annotations.json
COPY build/annotations.manual.json /app/build/annotations.manual.json
COPY build/annotations.resolved.json /app/build/annotations.resolved.json
COPY build/debug_overlay.png /app/build/debug_overlay.png
COPY build/free_zones.json /app/build/free_zones.json
COPY build/regions.json /app/build/regions.json
COPY build/transcript.json /app/build/transcript.json
COPY entrypoint.sh /app/entrypoint.sh

# Ensure runtime directories exist with appropriate permissions
RUN mkdir -p /app/build/temp_uploads /app/output && \
    chmod +x /app/entrypoint.sh

# Container healthcheck using Streamlit internal health endpoint
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:${PORT:-8501}/_stcore/health || exit 1

EXPOSE 8501

ENTRYPOINT ["/app/entrypoint.sh"]
