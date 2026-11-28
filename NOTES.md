# PW-Annotator — Design Notes

## Phase 3: Image Analysis, OCR & Free-Zone Detection (2026-11-28)

### Key Decisions & Findings

1. **OCR Extraction & Hierarchical Structure**:
   - EasyOCR successfully extracted the 5 core slide lines:
     - `r1`: Question statement `[23.0, 49.0, 717.0, 92.0]`
     - `r2`: Option (A) `[23.0, 111.0, 159.0, 147.0]`
     - `r3`: Option (B) `[23.0, 153.0, 159.0, 189.0]`
     - `r4`: Option (C) `[23.0, 195.0, 159.0, 233.0]`
     - `r5`: Option (D) `[23.0, 237.0, 161.0, 275.0]`
   - Generated 23 token-level regions with `parent_id` linkage, enabling targeted highlighting of individual terms like `A`, `(1, 2)`, and `(4, 6)`.

2. **Watermark vs Logo Treatment**:
   - **Watermark**: Faint central PW watermark was filtered out using confidence thresholding (`conf < 0.50`) and pixel luminance ($> 200$), allowing annotations to freely occupy that central canvas.
   - **Logo**: Top-right corner circular logo `[840.0, 0.0, 1024.0, 150.0]` is registered as a strict no-go zone.

3. **Free Writing Zones**:
   - `free_1`: `right_of_options` (312,000 px²) — Primary workspace to the right of options, below logo.
   - `free_2`: `bottom_spanning_workspace` (239,365 px²) — Wide horizontal band across bottom half.
   - `free_3`: `below_options` (41,160 px²) — Note column underneath options on left.

4. **Manual Override Posture**:
   - Full override logic implemented in `apply_manual_overrides()`.
   - Creation of `inputs/regions_override.json` intentionally deferred until user reviews the visual debug overlay at the Phase 3 checkpoint.

---

## Phase 2: Full Audio Transcription (2026-11-28)

- Converted `inputs/audio.mpeg` to `build/audio_16k_mono.wav` via FFmpeg without drift.
- Faster-Whisper `small` model transcribed 159 words across 11 segments spanning `0.53s` to `69.79s`.
- Evaluated English vs Hindi: selected `en` (0.9495 confidence) due to Indian English math terminology.
- Resolved "9-second truncation": smoke test generator had only been evaluated once (`next(segments)`).

---

## Milestone 1: Minimal End-to-End Rendering Pipeline (2026-11-28)

- Created Pydantic `Event` and `AnnotationPlan` schema in `src/schema.py`.
- Implemented pure deterministic frame renderer in `src/render.py`.
- Progressive highlight animation with multiply blending and edge micro-jitter.
- Streamed frames directly to FFmpeg with aspect-preserving padding (`1920x1080`) and audio muxing (`-c:a copy`).
