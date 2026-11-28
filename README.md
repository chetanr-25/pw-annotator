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
- **Vector Graphics & Rendering**: PyCairo 1.29.2 (2D vector graphics with subpixel anti-aliasing)
- **Audio Processing**: PyAV 19.0.2 + faster-whisper 1.2.1 (CTranslate2)
- **OCR & Computer Vision**: EasyOCR 1.7.2, OpenCV 5.1, NumPy 2.5
- **AI & Planning**: Google GenAI SDK (Gemini API)
- **Validation**: Pydantic v2
- **Video Assembly**: FFmpeg 9.0.2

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
│   ├── audio.mpeg          # Narration audio
│   └── background.png      # Slide background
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
├── build/                  # Intermediate JSON files (annotations.json)
├── output/                 # Rendered video files and preview frames
├── .env.example            # Environment configuration template
├── .gitignore              # Version control exclusions
├── requirements.txt        # Python dependencies
└── README.md
```

---

## 5. Installation & Setup

### Prerequisites
- macOS or Linux with FFmpeg and Cairo installed:
  ```bash
  # macOS (Homebrew)
  brew install ffmpeg cairo pkgconf
  ```

### Virtual Environment Setup
```bash
git clone <repo-url> pw-annotator
cd pw-annotator

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Environment Configuration
Copy the configuration template and add your Gemini API Key:
```bash
cp .env.example .env
```
Edit `.env`:
```ini
GOOGLE_API_KEY=your_gemini_api_key_here
```

---

## 6. Usage Instructions

### Rendering Pipeline (Milestone 1)
To render an educational video from a timed `annotations.json` plan:
```bash
python -m src.cli render --events build/annotations.json --out output/test.mp4
```

CLI Options:
- `--events`: Path to input annotations JSON plan (required).
- `--out`: Path to output MP4 video file (required).
- `--background`: Path to slide background image (default: `inputs/background.png`).
- `--audio`: Path to narration audio (default: `inputs/audio.mpeg`).
- `--fps`: Target frame rate (default: `30`).
- `--width`: Canvas width, padded without distortion (default: `1920`).
- `--height`: Canvas height, padded without distortion (default: `1080`).

---

## 7. Development Roadmap

- [x] **Phase 0**: Project scaffold, dependency installation, smoke testing, Git setup.
- [x] **Milestone 1**: Minimal end-to-end rendering pipeline (`schema.py`, `render.py`, `cli.py`, FFmpeg muxing, highlight animation).
- [ ] **Phase 1**: Audio transcription with word-level timestamps (`transcribe.py`).
- [ ] **Phase 2**: Background OCR & Free-Zone spatial mapping (`analyze_image.py`).
- [ ] **Phase 3**: LLM Annotation Planner & Pydantic Schema integration (`planner.py`, `validate.py`).
- [ ] **Phase 4**: Humanized stroke generation & mathematical handwriting (`strokes.py`).
- [ ] **Phase 5**: Full end-to-end automated pipeline assembly.
