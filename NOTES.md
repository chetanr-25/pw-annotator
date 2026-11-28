# PW-Annotator — Design Notes

## Phase 2: Full Audio Transcription (2026-11-28)

### Key Decisions & Findings

1. **Audio Preprocessing**:
   - Converted `inputs/audio.mpeg` to `build/audio_16k_mono.wav` using FFmpeg (`-ar 16000 -ac 1 -c:a pcm_s16le`).
   - Duration is strictly conserved: `70.805333s` original vs `70.805313s` processed ($<20\mu\text{s}$ delta).
   - Solved PyAV 19.0.2 incompatibility by reading WAV into normalized float32 NumPy array and passing directly to Whisper.

2. **Resolution of the "9-Second Truncation" Issue**:
   - `faster_whisper.WhisperModel.transcribe()` returns a generator.
   - The earlier smoke test called `next(segments)` once, which only yielded segment 1 (`0.0 -> 9.0s`).
   - Iterating the generator to exhaustion yields all 11 segments spanning `0.53s` to `69.79s`.

3. **Language Selection: English (`en`) vs Hindi (`hi`)**:
   - Auto-detection: `en` (probability `0.9495`).
   - Forced Hindi (`language="hi"`): Whisper forced Devanagari script for the English word *"So"* as *"तो"*, while keeping 98% of the rest of the text in Roman English.
   - Selected `en`: Teacher speaks Indian English with standard English math terms (*"under root of"*, *"minus"*, *"whole square"*). English transcription is 100% coherent and matches the slide text.

4. **Speech Coverage**:
   - Final word timestamp: `69.790s` (*"you."* in *"thank you"*).
   - Audio duration: `70.81s`.
   - Speech coverage: `98.6%`.
   - Trailing silence: `1.02s` (natural silence after narration ends).

---

## Milestone 1: Minimal End-to-End Rendering Pipeline (2026-11-28)

- Created Pydantic `Event` and `AnnotationPlan` schema in `src/schema.py`.
- Implemented pure deterministic frame renderer in `src/render.py`.
- Implemented progressive highlight animation with multiply blending and edge micro-jitter.
- Streamed frames directly to FFmpeg with aspect-preserving padding (`1920x1080`) and audio muxing (`-c:a copy`).
- Verified with ffprobe: `output/test.mp4` (30 FPS, 71.80s, H.264 High, MP3 audio).
