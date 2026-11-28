# Compatibility and Testing Report

## Executive Summary
This report evaluates the execution environment, package compatibility, and smoke test results for the **PW-Annotator** automated annotation engine on macOS ARM64.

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

| Library | Version | Smoke Test Performed | Result | Notes |
|---|---|---|---|---|
| **pycairo** | 1.29.2 | Surface creation, arc rendering, PNG export (`/tmp/test_cairo.png`) | ✅ PASSED | Clean vector rendering |
| **opencv-python** | 5.1.0.95 | Blank image creation, geometric draw, PNG export (`/tmp/test_cv2.png`) | ✅ PASSED | Image I/O working |
| **google-genai** | 3.6.1 | Client instantiation (`genai.Client`) | ✅ PASSED | SDK ready for Gemini |
| **PyAV (`av`)** | 19.0.2 | Container probe on `inputs/audio.mpeg`, duration extraction (70.81s) | ✅ PASSED | Audio container decoding works |
| **torch** | 2.15.0 | Tensor creation and mathematical operations | ✅ PASSED | MPS/CPU ready |
| **faster-whisper** | 1.2.1 | `WhisperModel('tiny')` instantiation + audio transcription | ⚠️ PASSED with adaptation | Fails if passing file path directly due to `av.open(metadata_errors=...)`. Succeeded when passing NumPy array. |
| **easyocr** | 1.7.2 | Module loading, PyTorch backend check, constructor dry-run | ⏳ PENDING DOWNLOAD | Requires ~105 MB model download (`craft_mlt_25k.pth` + `english_g2.pth`) |
| **hershey-fonts** | 2.1.0 | Import and glyph table inspection | ✅ PASSED | Functional, but limited aesthetics |

---

## 3. Discovered Conflicts & Resolutions

### Conflict 1: `faster-whisper` vs `PyAV 19.0.2`
- **Symptom**: `TypeError: open() got an unexpected keyword argument 'metadata_errors'` when calling `WhisperModel.transcribe('audio.mpeg')`.
- **Root Cause**: PyAV 14.0+ removed the deprecated `metadata_errors` parameter. `faster-whisper`'s internal `decode_audio` still passes it.
- **Resolution**: In `src/transcribe.py`, PW-Annotator implements its own clean PyAV audio loader that yields a 16kHz float32 NumPy array. `WhisperModel.transcribe(audio_np)` bypasses the buggy method and runs with 100% success.

### Conflict 2: Duplicate Symbol Warning (`cv2` vs `av`)
- **Symptom**: `objc: Class AVFFrameReceiver is implemented in both ... cv2 ... and ... av ...`.
- **Root Cause**: `opencv-python` bundles macOS AVFoundation capture classes that clash with PyAV's bundled dylibs.
- **Resolution**: `opencv-python-headless` is installed alongside `pycairo`. In video generation, frames are rendered in-memory and piped directly to FFmpeg CLI, avoiding duplicate GUI/AVFoundation bindings.
