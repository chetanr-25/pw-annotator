# Development Log

## 2026-11-28 — Phase 2: Full Audio Transcription & Word Timestamps

### Activities & Deliverables
- **Audio Preprocessing (`src/transcribe.py`)**:
  - Implemented `convert_audio_to_wav()` using FFmpeg to convert `inputs/audio.mpeg` to 16 kHz mono 16-bit PCM WAV (`build/audio_16k_mono.wav`).
  - Verified duration: Original `70.805333s` vs Processed `70.805313s` (difference $< 20\mu\text{s}$, zero drift).
  - Bypassed PyAV 19.0.2 `metadata_errors` bug by directly feeding normalized `float32` NumPy arrays to Whisper.

- **Investigation: Why Previous Test Captured Only ~9 Seconds**:
  - `faster_whisper.WhisperModel.transcribe()` returns a Python **generator** of segments, not a materialized list.
  - The previous smoke test called `next(segments)` once to inspect the first segment, terminating after the first 9.0s chunk.
  - When iterated completely (`for s in segments` or `list(segments)`), Whisper transcribes all segments across the entire 70.81s recording without truncation.

- **Comparative Language Evaluation (English vs Hindi)**:
  - **Auto-Detection**: Detected language `en` with probability `0.9850` (and `0.9495` on full VAD).
  - **Hindi Run (`language="hi"`)**: Evaluated full transcription with Hindi forced. Result: Whisper forced Devanagari script for the English discourse marker *"So"* as *"तो"* (e.g. *"तो, the question reads as..."*, *"तो, substituting..."*), while leaving 98% of the rest of the text in Roman English.
  - **Decision**: Selected `en` (English). The teacher is speaking Indian English with standard English mathematical terminology (*"square root of"*, *"minus"*, *"whole square"*). The English transcript is 100% coherent and matches the slide text.

- **Validation & Output (`build/transcript.json`)**:
  - Total segments: 11
  - Total words: 159 words with start/end timestamps
  - First word: *"Hello"* at `0.530s`
  - Final word: *"you."* at `69.790s`
  - Speech coverage: `98.6%` (last `1.02s` is natural trailing silence after *"thank you"*)
  - Rigorous validator checks: non-negative timestamps, monotonic ordering, non-empty text, duration bounds.

- **Automated Test Suite (`tests/test_transcribe.py`)**:
  - 5 unit tests covering WAV conversion, schema validation, word timestamp validity, coverage thresholds, and error handling.
  - All tests passed in 0.15s.

---

## 2026-11-28 — Milestone 1: Minimal End-to-End Rendering Pipeline

### Activities & Deliverables
- **Data Schema (`src/schema.py`)**:
  - Implemented `Event` Pydantic model with fields: `id`, `type`, `t_start`, `t_end`, `bbox`, `text`, `color`, `params`.
  - Added strict validation rules for timestamps (`t_start >= 0`, `t_end > t_start`) and bounding boxes (`len == 4`, `x1 < x2`, `y1 < y2`, `x1, y1 >= 0`).
  - Implemented `AnnotationPlan` container supporting both list and dictionary payload parsing.

- **Deterministic Frame Renderer (`src/render.py`)**:
  - Implemented `frame(t, events, background) -> np.ndarray`.
  - Implemented cubic smoothstep ease-in-out progress interpolation.
  - Implemented left-to-right progressive translucent highlight with Cairo anti-aliased mask.
  - Implemented multiply-style blending: preserves dark text without washing out or obscuring, applies warm yellow tint to bright pixels.
  - Added deterministic edge micro-wobble and angled chisel tip.
  - Added clean extension stubs for `underline`, `circle`, `arrow`, `write`, `draw`, and `tick`.

- **FFmpeg Video Generation Pipeline & CLI (`src/cli.py`)**:
  - Implemented `python -m src.cli render --events <json> --out <mp4>`.
  - Native resolution frame rendering (1024x570) streamed directly into FFmpeg stdin pipe (`rawvideo`).
  - Filter graph scales and pads to 1920x1080 without geometric distortion (`scale=1920:1080:force_original_aspect_ratio=decrease:flags=lanczos,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=white`).
  - Audio muxing via stream copy (`-c:a copy`) preserving exact 48kHz stereo bitstream.
  - Total video duration set to audio duration + 1.0s (71.80s).

- **Testing & Verification**:
  - Rendered `output/test.mp4` (2154 frames @ 30 FPS, duration 71.80s).
  - Extracted visual verification preview frames at 1.0s, 2.75s, and 4.0s.
  - Verified streams with `ffprobe` (1920x1080, 30 FPS, H.264 High profile, MP3 audio 48kHz stereo).

---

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
