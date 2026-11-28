# Compatibility and Testing Report

## Executive Summary
This report details the execution environment, package compatibility, and testing results for the **PW-Annotator** project, including the verified first minimal end-to-end rendering pipeline and the full Phase 2 audio transcription engine.

---

## 1. Environment Specifications

| Parameter | Value | Status |
|---|---|---|
| **Operating System** | macOS 26.6.2 (Darwin Kernel 25.6.0) | Supported |
| **Architecture** | ARM64 (Apple Silicon M2 / T8112) | Supported |
| **Python Version** | Python 3.14.6 (Anaconda base environment) | Active |
| **Conda Version** | conda 26.5.3 | Operational |
| **FFmpeg Version** | ffmpeg 9.0.2 (Apple clang 21.0.0, Neon enabled) | Operational |
| **System Libraries** | Cairo 1.18.6, pkgconf 3.0.11 via Homebrew | Operational |

---

## 2. Phase 2 Audio Transcription Verification

### Audio Preprocessing & Conversion
- **Input**: `inputs/audio.mpeg` (`70.805333s`, MPEG Audio Layer 3, 48 kHz stereo)
- **Output**: `build/audio_16k_mono.wav` (`70.805313s`, PCM 16-bit little-endian, 16 kHz mono)
- **Duration Match**: Delta = `0.000020s` (20 microseconds, zero temporal drift)

### Model & Transcription Metrics
- **Model**: `faster-whisper` (`small`, `compute_type="int8"`, CPU)
- **VAD Filter**: Enabled (`vad_filter=True`)
- **Word Timestamps**: Enabled (`word_timestamps=True`)
- **Language Detection**: `en` (English) with `0.9495` confidence
- **Total Segments**: 11
- **Total Words**: 159 words with verified timestamps
- **First Word Timestamp**: `0.530s` (*"Hello"*)
- **Final Word Timestamp**: `69.790s` (*"you."*)
- **Speech Coverage**: `98.6%` (Trailing silence from 69.79s to 70.81s = 1.02s)

### Comparative Language Analysis (English vs Hindi)
- Teacher speech is Indian English reading and solving a geometry problem.
- When transcribed with `language="hi"`, Whisper transliterates English *"So"* into Devanagari *"तो"* while keeping math terms in English, causing mixed-script noise.
- English transcription (`language="en"`) is 100% clean, coherent, and verbatim matches spoken words and mathematical expressions.

### Unit Test Execution (`tests/test_transcribe.py`)
```text
test_audio_conversion_duration ... ok
test_transcript_json_schema ... ok
test_transcription_coverage_not_truncated ... ok
test_validate_transcript_raises_on_invalid_data ... ok
test_word_timestamps_validity ... ok
Ran 5 tests in 0.147s - OK
```

---

## 3. Minimal Renderer Pipeline Verification (`output/test.mp4`)

### Pipeline Execution Details
- Command: `python -m src.cli render --events build/annotations.json --out output/test.mp4`
- Total frames rendered: `2154` frames @ `30 FPS`
- Wall-clock render time: `40.44s` (~`53.3 FPS` real-time throughput)
- Output file size: `1.69 MB`

### FFprobe Stream Analysis
```text
=== Video Stream (v:0) ===
codec_name=h264
profile=High
width=1920
height=1080
avg_frame_rate=30/1 (30 FPS)
duration=71.800000 s
nb_frames=2154

=== Audio Stream (a:0) ===
codec_name=mp3
sample_rate=48000 Hz
channels=2 (stereo)
duration=70.805333 s
nb_frames=2952
bit_rate=115 kb/s

=== Container Format ===
format_name=mov,mp4,m4a,3gp,3g2,mj2
duration=71.800000 s
size=1,771,081 bytes
```
