# PW-Annotator — Design Notes

## Phase 0: Scaffold & Architecture Verification (2026-11-28)

### Verification Findings & Decisions

1. **Python Environment**:
   - Python 3.14.6 running in `.venv` (Anaconda base / macOS ARM64 Apple Silicon).
   - Core libraries (`pycairo`, `numpy`, `opencv-python`, `torch`, `google-genai`) are functional.

2. **Critical Dependency Insight — faster-whisper vs PyAV 19.0.2**:
   - `faster-whisper 1.2.1` internal `decode_audio()` method fails when passed a file path string because it provides `metadata_errors="ignore"` to `av.open()`, an argument removed in PyAV 14.0+.
   - **Fix**: In `src/transcribe.py`, decode audio directly using PyAV / ffmpeg into a 16kHz float32 NumPy array and pass `audio_np` to `WhisperModel.transcribe()`. Verified 100% working.

3. **EasyOCR Model Download Notice**:
   - Model download is required upon first reader instantiation: CRAFT detector (~80 MB) and English recognition model (~25 MB).
   - Dry-run constructor test verified missing local weights without downloading. Model downloads will be initiated upon user confirmation for Phase 2.

4. **Handwriting Analysis (Hershey Fonts vs Vector Paths)**:
   - Hershey fonts are 1960s plotter fonts lacking mathematical glyph coverage (radicals, fractions) and looking mechanical.
   - Recommended: Keep PyCairo as vector backend; generate smooth cubic Bezier paths with Gaussian jitter for diagrams/strokes and use handwriting OpenType fonts (*Caveat* / *Kalam*) for equations.

5. **Version Control**:
   - Git repository initialized.
   - Full `.gitignore` configured to guard against `.env`, `.venv`, binaries, and generated frames.
   - Initial commit: `2744e52` (`chore: initialize project structure and git repository`).
