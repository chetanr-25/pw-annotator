# Technical Decisions & Trade-Offs

## 1. Vector Rendering Engine: PyCairo

### Selected: `pycairo`
- **Rationale**:
  - Stable C-level integration on macOS ARM64 (Apple Silicon).
  - Native support for sub-pixel anti-aliasing, alpha-blended overlay compositing, and precise path rendering (`cairo.Context`).
  - Seamless memory buffer exchange with NumPy arrays (`cairo.ImageSurface.create_for_data` / `surface.get_data()`) allowing zero-copy or minimal-copy frame passing to OpenCV and FFmpeg pipes.
- **Alternatives Considered**:
  - `skia-python`: Powerful, but installation on cutting-edge Python versions (3.14) often requires building complex Skia C++ toolchains with depot_tools. PyCairo compiles cleanly in seconds via Meson/pkg-config.

---

## 2. Audio Transcription: faster-whisper (CTranslate2)

### Selected: `faster-whisper`
- **Rationale**:
  - Up to 4x faster than standard OpenAI Whisper with lower memory footprint.
  - Provides native word-level timestamps (`word_timestamps=True`), essential for synchronizing stroke appearance with spoken words.
  - Local cached models (`tiny`, `base`) available on machine.
- **Compatibility Note**:
  - PyAV 19.0.2 removed the `metadata_errors` keyword argument from `av.open()`. `faster-whisper`'s default `decode_audio` utility triggers this error.
  - **Solution**: Implement an audio decoder in `transcribe.py` using PyAV/ffmpeg that decodes directly to a 16kHz float32 NumPy array and passes it to `WhisperModel.transcribe(audio_np)`.

---

## 3. Optical Character Recognition (OCR): EasyOCR

### Selected: `easyocr`
- **Rationale**:
  - Pure Python + PyTorch pipeline with no external native Tesseract runtime requirement.
  - Native bounding-box extraction with confidence scores.
  - Excellent multi-language support (English, Hindi, Devanagari script).
- **Resource Footprint**:
  - Requires one-time download of CRAFT text detector (~80 MB) and English recognition model (~25 MB) upon first reader instantiation.

---

## 4. Handwriting & Mathematical Stroke Generation

### Decision: PyCairo Vector Paths + FreeType/Handwritten TTF vs Hershey Fonts
- **Finding on Hershey Fonts**:
  - OpenCV Hershey fonts are 1960s plotter stroke fonts. They lack modern mathematical glyphs (roots, fractions), dynamic pressure, and look artificial rather than like human handwriting.
- **Recommended Approach**:
  - Use PyCairo vector paths (`ctx.curve_to`, `ctx.line_to`) with procedural micro-jitter for shapes (underlines, bounding boxes, coordinate axes, right triangles).
  - Use custom teacher-style OpenType/TTF handwriting fonts (e.g. *Caveat*, *Kalam*, or *Architects Daughter*) rendered via Cairo path extraction or FreeType for equations and text, with progressive stroke revealing over time $t$.
