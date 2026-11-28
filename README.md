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
- **Vector Graphics & Rendering**: PyCairo 1.29.2 (2D vector graphics with anti-aliasing)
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
│   ├── transcribe.py       # Audio transcription & word timestamps
│   ├── analyze_image.py    # OCR and free-zone spatial mapping
│   ├── planner.py          # LLM annotation generation
│   ├── validate.py         # Schema and collision validation
│   ├── strokes.py          # Humanized stroke generator
│   ├── render.py           # Frame renderer and FFmpeg stream
│   └── cli.py              # CLI entrypoint
├── build/                  # Intermediate JSON files (gitignored)
├── output/                 # Rendered video files (gitignored)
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

To run the full end-to-end pipeline:
```bash
python -m src.cli --background inputs/background.png --audio inputs/audio.mpeg --output output/final.mp4
```

To run individual pipeline stages:
```bash
# 1. Transcribe audio with timestamps
python -m src.transcribe inputs/audio.mpeg --out build/transcript.json

# 2. Analyze background image free zones
python -m src.analyze_image inputs/background.png --out build/regions.json

# 3. Generate annotation plan via LLM
python -m src.planner --transcript build/transcript.json --regions build/regions.json --out build/annotations.json

# 4. Render frames and assemble final video
python -m src.render --annotations build/annotations.json --audio inputs/audio.mpeg --out output/final.mp4
```

---

## 7. Development Roadmap

- [x] **Phase 0**: Project scaffold, dependency installation, smoke testing, Git setup.
- [ ] **Phase 1**: Audio transcription with word-level timestamps (`transcribe.py`).
- [ ] **Phase 2**: Background OCR & Free-Zone spatial mapping (`analyze_image.py`).
- [ ] **Phase 3**: LLM Annotation Planner & Pydantic Schema (`planner.py`, `validate.py`).
- [ ] **Phase 4**: Humanized stroke generation & handwriting renderer (`strokes.py`, `render.py`).
- [ ] **Phase 5**: Video assembly, FFmpeg audio muxing, and end-to-end validation.
