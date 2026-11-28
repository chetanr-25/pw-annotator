# PW-Annotator

Automated teacher-style mathematical video annotation system. PW-Annotator takes a question slide background and a teacher's spoken narration audio to generate a synchronized video where handwritten annotations, highlights, formulas, and geometric diagrams appear dynamically as spoken.

---

## 1. Problem Statement & Overview

In educational video production, manually syncing stylus handwriting, step-by-step mathematical proofs, and callouts to teacher audio is labor-intensive. 

**PW-Annotator** automates this workflow:
- **Audio Analysis**: Transcribes teacher narration with word-level timestamps.
- **Slide Intelligence**: Maps existing text and detects "free zones" to prevent overlapping.
- **AI Planning**: Generates a deterministic, timed annotation script (`annotations.json`).
- **Deterministic Rendering**: Draws natural humanized handwriting, shapes, and formulas frame-by-frame and muxes with audio into an MP4 video.

---

## 2. Pipeline Architecture

```
inputs/audio.mpeg      ──► transcribe.py (faster-whisper) ──┐
                                                            ├──► planner.py (LLM) ──► annotations.json ──► validate.py ──► render.py (PyCairo) ──► ffmpeg ──► output.mp4
inputs/background.png  ──► analyze_image.py (EasyOCR)     ──┘
```

**Key Principle**: The LLM creates an explicit, timed JSON plan and never draws pixels directly. A deterministic Python renderer generates every frame. Any annotation can be tuned by editing a single JSON line without re-running the AI model.

---

## 3. Technology Stack

- **Language & Runtime**: Python 3.14.6 / 3.12+ (macOS ARM64)
- **Transcription**: `faster-whisper 1.2.1` (`small` model, `int8` quantization, VAD filter)
- **OCR & Computer Vision**: `EasyOCR 1.7.2`, `OpenCV 5.1`, `NumPy 2.5`
- **Vector Graphics & Rendering**: `pycairo 1.29.2` (2D vector graphics with subpixel anti-aliasing)
- **Audio Processing**: `PyAV 19.0.2` & `FFmpeg 9.0.2`
- **AI & Planning**: Google GenAI SDK (Gemini API)
- **Validation**: Pydantic v2
- **Video Assembly**: `FFmpeg 9.0.2`

---

## 4. Project Structure

```
pw-annotator/
├── docs/                   # System documentation
│   ├── architecture.md     # Pipeline and component design
│   ├── development-log.md  # Historical phase progression
│   ├── technical-decisions.md # Trade-offs and rationale
│   └── testing-report.md   # Compatibility and verification
├── inputs/                 # Raw input files
│   ├── audio.mpeg          # Narration audio (70.81s)
│   ├── background.png      # Slide background (1024x570)
│   └── regions_override.json # Optional manual region overrides
├── src/                    # Pipeline source code
│   ├── __init__.py
│   ├── schema.py           # Pydantic models for timed annotations
│   ├── transcribe.py       # Audio transcription & word timestamps
│   ├── analyze_image.py    # OCR and free-zone spatial mapping
│   ├── planner.py          # LLM annotation generation
│   ├── validate.py         # Schema and collision validation
│   ├── strokes.py          # Humanized stroke generator
│   ├── render.py           # Pure deterministic frame(t) renderer
│   └── cli.py              # CLI entrypoint and FFmpeg pipeline
├── tests/                  # Automated test suite
│   ├── test_transcribe.py  # Unit tests for audio transcription
│   └── test_analyze_image.py # Unit tests for OCR and free-zone detection
├── build/                  # Intermediate outputs
│   ├── audio_16k_mono.wav  # Preprocessed audio
│   ├── transcript.json     # Word-level timestamped transcription
│   ├── regions.json        # Line and token OCR bounding boxes
│   ├── free_zones.json     # Spatial annotation free zones
│   ├── debug_overlay.png   # Visual debug overlay of regions & free zones
│   └── annotations.json    # Timed annotation events
├── output/                 # Rendered video files and preview frames
├── .env.example            # Environment configuration template
├── .gitignore              # Version control exclusions
├── requirements.txt        # Python dependencies
└── README.md
```

---

## 5. Usage Instructions

### Phase 5: Annotation Validation & Layout
Validate, layout, synchronize, and collision-check the planned annotations:
```bash
# Validate Gemini-generated annotations
python -m src.validate --input build/annotations.gemini.json --output build/annotations.resolved.json

# Or validate default annotations
python -m src.validate
```

Key features:
- **Spatial Layout & Cursor Engine**: Dynamically calculates text wrapping and fitting font sizes (1.3 line-height multiplier) and stacks successive writing steps vertically without overlap.
- **Timing Synchronization**: Applies configurable `SYNC_OFFSET` (0.3s) exactly once, clamps negative start times, and enforces `MIN_EVENT_DURATION` (0.5s).
- **Writing Gap Guarantee**: Enforces minimum 0.15s gap between consecutive write events.
- **Rigorous Collision Detection**: Rejects events extending outside image or free-zone boundaries and prevents distinct writing events from colliding.
- **Output Artifact**: Saves complete layout metadata to `build/annotations.resolved.json`.

### Phase 4: Annotation Planning
Generate a synchronized annotation plan from slide, OCR regions, free zones, and audio transcript:
```bash
# Using Google Gemini API (Multimodal LLM)
python -m src.planner

# Using offline manual fallback (No API key required)
python -m src.planner --fallback
```

Key features:
- **Multimodal Context**: Ingests background image, line/token OCR regions, free zones, and word-level timestamps.
- **ID-Based Targeting**: Never outputs pixel coordinates; references region IDs (for highlights/ticks) or free-zone IDs (for write/draw).
- **Local Coordinate System**: Drawing primitives and text placement use local `[0, 100]` coordinates within the chosen free zone.
- **Coordinate Resolution**: Deterministically resolves target regions and local coordinates to absolute image pixel bounding boxes.
- **Resilient Retry Loop**: Automatically retries up to 3 times feeding exact Pydantic schema validation errors back to Gemini.
- **Offline Fallback**: `build/annotations.manual.json` enables testing and deterministic execution without internet or API credentials.

### Phase 3: Image Analysis & Free-Zone Detection
To detect text regions, line/token hierarchy, and free writable zones:
```bash
python -m src.analyze_image inputs/background.png
```

Generated files:
- `build/regions.json`: Line and token bounding boxes.
- `build/free_zones.json`: Prioritized free zones sorted by descending area.
- `build/debug_overlay.png`: Visual verification overlay.

### Phase 2: Audio Transcription
```bash
python -m src.transcribe inputs/audio.mpeg --out build/transcript.json
```

### Milestone 1: Video Rendering Pipeline
```bash
python -m src.cli render --events build/annotations.json --out output/test.mp4
```

### Running Tests
```bash
python3 -m unittest discover -s tests -v
```

---

## 6. Development Roadmap

- [x] **Phase 0**: Project scaffold, dependency installation, smoke testing, Git setup.
- [x] **Milestone 1**: Minimal end-to-end rendering pipeline (`schema.py`, `render.py`, `cli.py`, FFmpeg muxing, highlight animation).
- [x] **Phase 2**: Complete audio transcription with word-level timestamps (`src/transcribe.py`).
- [x] **Phase 3**: Background OCR & Free-Zone spatial mapping (`src/analyze_image.py`).
- [ ] **Phase 4**: LLM Annotation Planner & Pydantic Schema integration (`planner.py`, `validate.py`).
- [ ] **Phase 5**: Humanized stroke generation & mathematical handwriting (`strokes.py`).
- [ ] **Phase 6**: Full end-to-end automated pipeline assembly.
