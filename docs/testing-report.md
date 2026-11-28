# Compatibility and Testing Report

## Executive Summary
This report details the execution environment, package compatibility, and testing results for the **PW-Annotator** project, including the verified first minimal end-to-end rendering pipeline.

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

## 2. Dependency Compatibility & Smoke Test Matrix

| Library | Version | Test Performed | Result | Notes |
|---|---|---|---|---|
| **pycairo** | 1.29.2 | Progressive highlight mask with subpixel anti-aliasing | ✅ PASSED | Fast, deterministic C-vector rendering |
| **opencv-python** | 5.1.0.95 | Image loading & color space transformation (BGR <-> RGB) | ✅ PASSED | Working cleanly with NumPy buffers |
| **google-genai** | 3.6.1 | Client instantiation (`genai.Client`) | ✅ PASSED | Ready for future planner phase |
| **PyAV (`av`)** | 19.0.2 | Container probe on `inputs/audio.mpeg`, duration extraction (70.81s) | ✅ PASSED | Audio container decoding works |
| **torch** | 2.15.0 | Tensor creation and mathematical operations | ✅ PASSED | MPS/CPU ready |
| **faster-whisper** | 1.2.1 | `WhisperModel('tiny')` transcription with NumPy buffer | ✅ PASSED | Successfully bypassed PyAV metadata_errors bug |
| **easyocr** | 1.7.2 | Module loading, PyTorch backend check, constructor dry-run | ⏳ PENDING DOWNLOAD | Requires ~105 MB model download upon first OCR run |
| **hershey-fonts** | 2.1.0 | Import and glyph table inspection | ✅ PASSED | Functional |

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

### Visual Verification Preview Frames
- `output/frame_1.0s.png`: $t = 1.0\text{s}$ (Pre-event). Verified 0 modified pixels; unstarted highlight is completely invisible.
- `output/frame_2.75s.png`: $t = 2.75\text{s}$ (Mid-event, 50% ease-in-out progress). Highlight spans $x = 40$ to $713$ on the 1080p canvas with chisel-tip leading edge.
- `output/frame_4.0s.png`: $t = 4.0\text{s}$ (Post-event). Highlight completely covers the question statement ($x = 40$ to $1342$), remains visible, and retains 100% black text contrast.
