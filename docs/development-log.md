# Development Log

## 2026-11-28 — Phase 0: Project Scaffold & Environment Setup

### Activities
- Created project folder layout: `inputs/`, `src/`, `build/`, `output/`, `docs/`.
- Copied reference media into `inputs/`:
  - `inputs/background.png`: 16:9 slide containing coordinates question $A(1,2)$ and $B(4,6)$ with options (A)–(D).
  - `inputs/audio.mpeg`: 70.81s teacher narration (English/Hinglish).
- Installed system-level dependencies via Homebrew:
  - `cairo` (1.18.6) and `pkgconf` for vector graphics rendering.
  - Verified `ffmpeg` (version 9.0.2).
- Set up Python virtual environment (`.venv`) based on Python 3.14.6.
- Installed required packages: `faster-whisper`, `pillow`, `numpy`, `opencv-python`, `opencv-python-headless`, `pycairo`, `easyocr`, `hershey-fonts`, `pydantic`, `python-dotenv`, `google-genai`.

### Initial Compatibility Findings
- All 10 package imports verified successfully.
- PyAV 19.0.2 incompatibilty identified in `faster-whisper`: `faster-whisper` calls `av.open(..., metadata_errors="ignore")`, which PyAV 14+ removed. Resolvable by passing pre-decoded NumPy audio arrays directly to `WhisperModel.transcribe()`.
- Initialized Git version control with complete `.gitignore`.
