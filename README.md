# PW Smart Annotation System

Automated teacher-style mathematical video annotation system. PW-Annotator takes a question slide image and teacher audio narration to synthesize synchronized videos featuring natural handwritten annotations, dynamic formula reveal, OCR region highlights, and answer callouts aligned in lockstep with spoken speech.

---

## Architecture Flow

```text
Question Image ──> [Stage 2: Image Analysis / OCR] ──┐
                                                     │
Teacher Audio ───> [Stage 1: Transcription] ─────────┤
                                                     ▼
                                       [Stage 3: Gemini Planner]
                                                     │
                                                     ▼
                                             Annotation JSON
                                                     │
                                                     ▼
                                       [Stage 4: Validation & Layout]
                                                     │
                                                     ▼
                                       [Stage 5: Stroke Renderer]
                                                     │
Original Audio ──────────────────────────────────────┤
                                                     ▼
                                                Final MP4
                                                     │
                                                     ▼
                                              Streamlit UI
```

### Pipeline Stages

1. **Stage 1 — Audio Transcription (`src/transcribe.py`)**:
   - Transcribes audio narration using `Faster-Whisper` (CPU `int8` or MPS accelerated).
   - Generates millisecond-accurate word-level timestamps (`build/transcript.json`).
   - Extracts narration segments, detected language, and speech coverage.

2. **Stage 2 — Image Analysis & Free-Zone Mapping (`src/analyze_image.py`)**:
   - Performs OCR via `EasyOCR` to detect line-level and token-level bounding boxes (`build/regions.json`).
   - Classifies slide components (headers, question statements, options blocks, answer strips).
   - Identifies non-overlapping writable regions ("free zones") with pairwise spatial compatibility (`build/free_zones.json`).
   - Generates visual debugging overlay (`build/debug_overlay.png`).

3. **Stage 3 — Multimodal Annotation Planning (`src/planner.py`)**:
   - Synthesizes pedagogical annotation plans via Google Gemini Multimodal API (`gemini-2.5-flash` / `gemini-3.5-flash`).
   - Ingests slide image, OCR token regions, free zones, and word timestamps to anchor visual actions to spoken words.
   - Includes a deterministic, offline manual fallback mode (`--fallback`) requiring no API key or internet access.

4. **Stage 4 — Layout Validation & Spatial Resolution (`src/validate.py`)**:
   - Resolves semantic targets and zone IDs to pixel coordinates.
   - Enforces strict pedagogical ordering (e.g. answer ticking only after complete explanation).
   - Multi-pass dynamic zone allocation: automatically wraps lines, stacks successive writes vertically, and migrates to fallback free zones if vertical space is exhausted.
   - Applies configurable audio-visual lead offset (`--sync-offset 0.3s`) so pen-down motion starts naturally as the teacher begins speaking.
   - Produces canonical validated plan (`build/annotations.resolved.json`).

5. **Stage 5 — Humanized Stroke Rendering & Video Muxing (`src/strokes.py`, `src/render.py`)**:
   - Generates hand-drawn stroke geometry for 8 annotation types: `write`, `highlight`, `underline`, `circle`, `box`, `tick`, `arrow`, `draw`.
   - Procedural vector handwriting using Hershey stroke fonts, mathematical symbols ($\sqrt{\phantom{x}}$, superscripts, subscripts), and Chaikin bezier smoothing.
   - Progressive stroke reveal with realistic speed variation and active stylus pen-tip indicator.
   - Streams 30 FPS frames to `ffmpeg` and muxes original uncompressed audio track (`output/final.mp4`).

---

## Key Features

1. **Audio-Visual Speech Synchronization**: Word-level timing ensures mathematical formulas and derivations appear in lockstep with spoken explanations.
2. **Pedagogical Integrity**: Enforces strict teaching order. The correct option is never ticked or revealed before the teacher explains the derivation.
3. **Computer Vision & Spatial Mapping**: Automatically classifies slide structure and finds free writable zones, preventing handwriting from colliding with slide text or logos.
4. **Natural Humanized Handwriting**: Single-stroke vector rendering, organic line jitter, formula alignment, and pen-up/pen-down transitions.
5. **Arbitrary Image Resolution Support**: Supports standard and custom slide resolutions (1024x570, 1024x575, 1920x1080), automatically padding and scaling to standard 16:9 1080p canvas without distortion.
6. **Intelligent Stage Caching**: Computes SHA-256 hashes of inputs and parameters in `build/cache_manifest.json`, avoiding redundant OCR or Whisper transcription while instantly re-rendering when offsets or annotations change.
7. **Fast Render-Only Workflow**: Allows manual tweaking of timings, styling, or text without repeating transcription or Gemini planning.
8. **Interactive Streamlit Web Application**: Complete browser UI for uploading slides and audio, inspecting speech transcripts, live-editing annotation JSON, and downloading the final MP4.

---

## Supported Input Formats

- **Slide Images**: PNG, JPG, JPEG (automatically scaled and padded to 16:9 1080p canvas without distortion)
- **Audio Narration**: MPEG, MP3, WAV (automatically converted to 16kHz mono WAV for transcription; original audio stream is preserved in the final video)

---

## Installation & Setup (macOS)

### 1. System Prerequisites
Ensure you have `ffmpeg`, `ffprobe`, `cairo`, and `pkg-config` installed via Homebrew:
```bash
brew install ffmpeg cairo pkg-config
```

Verify `ffmpeg` and `ffprobe` are available on your PATH:
```bash
ffmpeg -version
ffprobe -version
```

### 2. Clone and Create Virtual Environment
```bash
cd pw-annotator
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Python Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure Gemini API Key
Copy the example environment configuration:
```bash
cp .env.example .env
```
Edit `.env` and set your Google Gemini API key:
```bash
GEMINI_API_KEY="your-gemini-api-key-here"
# Optional: Model override
# GEMINI_MODEL="gemini-2.5-flash"
```
*(Note: The system also supports offline `--fallback` mode, requiring no API key or internet access).*

---

## CLI Usage

### Complete End-to-End Pipeline (`run`)
Runs transcription, slide OCR, AI annotation planning, layout validation, and video rendering:
```bash
python -m src.cli run \
  --image inputs/background.png \
  --audio inputs/audio.mpeg \
  --out output/final.mp4 \
  --fps 30 \
  --sync-offset 0.3
```

**Options:**
- `--image <path>`: Path to question background image (default: `inputs/background.png`).
- `--audio <path>`: Path to teacher audio file (default: `inputs/audio.mpeg`).
- `--out <path>`: Path to output MP4 video file (default: `output/final.mp4`).
- `--fps <int>`: Video framerate (default: `30`).
- `--sync-offset <float>`: Pen lead time in seconds relative to speech (default: `0.3`).
- `--fallback`: Use verified manual template fallback if Gemini API is unavailable or fails.
- `--force`: Force complete regeneration, bypassing all cached stages.
- `--model <str>`: Override Gemini model name (default: `gemini-2.5-flash`).

### Fast Render-Only (`render-only`)
Re-render the video directly from `build/annotations.resolved.json` without re-running transcription, OCR, or Gemini:
```bash
python -m src.cli render-only \
  --out output/final.mp4 \
  --fps 30
```

**Options:**
- `--events <path>`: Path to resolved annotations JSON (default: `build/annotations.resolved.json`).
- `--image <path>`: Background slide image (default: `inputs/background.png`).
- `--audio <path>`: Audio narration file (default: `inputs/audio.mpeg`).
- `--out <path>`: Output MP4 path (default: `output/final.mp4`).
- `--fps <int>`: Video framerate (default: `30`).

---

## Streamlit Web Application

Launch the interactive web application:
```bash
streamlit run app.py
```

### UI Capabilities:
1. **Upload Question & Audio**: Drag-and-drop slide images and teacher voice recordings, or click **"Load Bundled Sample Inputs"**.
2. **Pipeline Progress**: Real-time progress indicators across all 5 pipeline stages.
3. **Narration Inspector**: View detected language, audio duration, speech segments, and word-level timestamps.
4. **Synchronized Timeline**: Chronological table showing event start/end times, durations, anchor words, and targets.
5. **JSON Live Editor & Re-render**: Edit annotation text, colors, or timings directly in the text editor. Validates schema and timing instantly, enabling one-click re-rendering.
6. **Video Player & Download**: Stream generated MP4 with synchronized narration and download with one click.

---

## Intelligent Caching System

Intermediate artifacts are persisted in `build/` and tracked in `build/cache_manifest.json`:
- `build/transcript.json`: Faster-Whisper word-level timestamps.
- `build/regions.json` & `build/free_zones.json`: OCR line/token boxes and available writing zones.
- `build/image_analysis.json`: Metadata summary of slide spatial layout.
- `build/annotations.json`: Planned timed annotation script.
- `build/annotations.resolved.json`: Resolved pixel coordinates and validated timing.
- `build/cache_manifest.json`: Input SHA-256 hashes, configs, and output hashes.

### Invalidation Logic:
- **Audio modified**: Invalidates transcription, planning, validation, and rendering.
- **Image modified**: Invalidates OCR analysis, planning, validation, and rendering.
- **Planner inputs or model changed**: Invalidates planning, validation, and rendering.
- **Sync offset changed**: Re-runs validation and rendering only (preserves OCR and transcription).
- **FPS changed**: Re-runs video rendering only.
- **Manual JSON edit**: Detects user edits in `build/annotations.resolved.json` and preserves them without overwriting.
- **`--force`**: Invalidates and re-runs all 5 stages from scratch.

---

## Example Input/Output Workflow

1. **Provide Inputs**:
   - Slide image: `inputs/background.png` ($1024 \times 570$) with question and 4 options.
   - Narration audio: `inputs/audio.mpeg` ($70.81\text{ s}$ teacher explanation).
2. **Execute Pipeline**:
   ```bash
   python -m src.cli run --image inputs/background.png --audio inputs/audio.mpeg --out output/final.mp4
   ```
3. **Inspect Output**:
   - `output/final.mp4`: $1920 \times 1080$, 30 FPS video with synchronized handwritten derivations and original audio.
   - Derivation formula $d = \sqrt{(x_2 - x_1)^2 + (y_2 - y_1)^2}$ reveals progressively during spoken explanation.
   - At $t \approx 65.45\text{ s}$, when the teacher concludes "So option number c will be the answer", Option C is ticked and highlighted.

---

## Running Automated Tests

Run the complete test suite across all modules:
```bash
.venv/bin/python3 -m unittest discover -s tests -v
```

### Verified Test Suite (78 Tests, 100% Pass Rate):
- `tests/test_analyze_image.py`: OCR hierarchy, token bounding boxes, free-zone detection, and manual override handling (7 tests).
- `tests/test_transcribe.py`: Audio extraction, Faster-Whisper transcription, and word-level timestamps (5 tests).
- `tests/test_planner.py`: Pydantic schema validation, anchor-word timestamp resolution, and fallback mode (14 tests).
- `tests/test_validate.py`: Coordinate resolution, spatial boundary checks, text wrapping, dynamic zone allocation, and timing validation (14 tests).
- `tests/test_strokes.py`: Stroke generators for all 8 annotation types, Chaikin smoothing, and math symbol geometry (18 tests).
- `tests/test_sync.py`: Audio timeline verification, video frame synchronization, and Option C early-reveal prevention (6 tests).
- `tests/test_resolution_scaling.py`: Arbitrary image resolutions, canvas auto-scaling, and writing-space allocation (5 tests).
- `tests/test_pipeline_and_cli.py`: CLI commands, SHA-256 intelligent stage caching, and stage ordering (4 tests).
- `tests/test_app.py`: Streamlit upload directory handling and live JSON editor validation (5 tests).

---

## Current Limitations

1. **Narration Language**: Prompts, heuristic alignments, and mathematical symbol tokenizers are optimized for English STEM curriculum narration (Faster-Whisper handles multilingual audio transcription, but planning prompts are English-targeted).
2. **Mathematical Notation**: Mathematical formulas are procedurally rendered using single-stroke Hershey vector fonts and algebraic layouts; complex nested multi-line LaTeX matrices or integral fractions are rendered in single-line bracketed notations.
3. **Dense Slides**: Question slides with full-bleed text or dense diagrams leave limited free writing space. The layout engine will wrap lines and scale down font sizes dynamically, but slides require at least one unoccluded zone of $\ge 100 \times 60\text{px}$.
4. **External System Binaries**: Requires `ffmpeg` and `ffprobe` binaries to be pre-installed and reachable on the operating system PATH.

---

## Deployment on Render (Docker)

PW-Annotator can be deployed directly to [Render](https://render.com) as a containerized Web Service using the included `Dockerfile` and `entrypoint.sh`.

### 1. Render Service Configuration
1. In the Render Dashboard, click **New +** and select **Web Service**.
2. Connect your GitHub repository (`chetanr-25/pw-annotator`).
3. Set **Runtime** to `Docker`.
4. Choose **Instance Type**:
   - **Recommended**: **Standard (2 GB RAM)** or higher.
   - *Important*: The 512 MB Free Tier will encounter Out-Of-Memory (OOM) errors during simultaneous PyTorch + Whisper model execution.
5. In **Environment Variables**, add:
   - `GEMINI_API_KEY`: Your Google Gemini API key.
   - `GEMINI_MODEL`: `gemini-3.5-flash` (or `gemini-2.5-flash`).
6. In **Advanced Settings**, set the **Health Check Path** to:
   - `/_stcore/health`
7. Click **Create Web Service**.

Render will automatically build the container, install system dependencies (`ffmpeg`, `cairo`), pre-cache the OCR and Whisper models, and route traffic to the assigned dynamic `$PORT`.

### 2. Local Docker Execution
To build and run the production container locally:
```bash
# Build the container image
docker build -t pw-annotator .

# Run the container locally
docker run -p 8501:8501 \
  -e GEMINI_API_KEY="your-gemini-api-key" \
  pw-annotator
```
Access the application at `http://localhost:8501`.

---

## Troubleshooting

- **Class AVFFrameReceiver Duplicate Warning**: This benign macOS warning occurs when both OpenCV and PyAV bundle FFmpeg dynamic libraries. It does not affect execution or video generation.
- **Gemini API Rate Limits**: Use `--fallback` flag or check `GEMINI_API_KEY` in `.env`.
- **FFmpeg Broken Pipe**: Verify input audio is not corrupted. PW-Annotator verifies audio duration using both PyAV and ffprobe before rendering.
