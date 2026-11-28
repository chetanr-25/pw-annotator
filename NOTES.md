# PW-Annotator — Design Notes

## Phase 0: Scaffold (2026-11-28)

### Decisions Made

1. **Python version**: Using Python 3.14.6 (Anaconda) — well above the 3.11+ requirement.
2. **Rendering engine**: Chose **pycairo** over skia-python.
   - Reason: pycairo has stable macOS/arm64 wheels, well-documented API, and excellent support for vector drawing, anti-aliased strokes, and alpha compositing — all critical for teacher-style handwriting.
   - Trade-off: skia-python has richer text shaping, but pycairo + HersheyFonts gives us single-stroke vector fonts that look hand-drawn, which is exactly what we want.
3. **OCR**: Chose **easyocr** over pytesseract.
   - Reason: easyocr works out-of-the-box without system-level Tesseract install, supports Hindi/English, and returns bounding boxes we can use for the free-zone map.
4. **LLM SDK**: Chose **google-genai** (Gemini API).
   - Reason: User likely has a Gemini API key via Antigravity; the google-genai SDK is lightweight and supports structured JSON output natively.
5. **Video pipeline**: pycairo renders frames as numpy arrays → OpenCV writes individual frames → ffmpeg muxes frames + audio into final MP4.

### Architecture Notes

- The LLM (planner.py) outputs a timed JSON script (`annotations.json`) and **never draws pixels**.
- The renderer (render.py) is fully deterministic: same `annotations.json` → same output.
- Any bad annotation can be fixed by editing one JSON line and re-rendering — no re-running the LLM.

### Open Questions

- Exact annotation schema (Phase 1 — planner)
- Stroke animation timing: how to sync "drawing" speed with teacher speech pace
- Whether to support Hinglish transcription or just English
