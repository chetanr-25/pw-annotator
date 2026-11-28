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

3. **Free Writing Zones & Overlap Relationships**:
   - `free_1`: `right_of_options` (312,000 px², `[200.0, 160.0, 1000.0, 550.0]`) — Primary workspace to the right of options, below logo.
   - `free_2`: `bottom_spanning_workspace` (239,365 px², `[23.0, 305.0, 1000.0, 550.0]`) — Wide horizontal band across bottom half.
   - `free_3`: `below_options` (41,160 px², `[23.0, 305.0, 191.0, 550.0]`) — Note column underneath options on left.
   - **Intersection & Containment Relationships**:
     - `free_1` overlaps `free_2`: Intersection box `[200.0, 305.0, 1000.0, 550.0]`, area 196,000 px² (62.82% of `free_1`, 81.88% of `free_2`). They are mutually exclusive alternative workspaces!
     - `free_3` is fully contained in `free_2`: `relationship: "subset"`, overlap area 41,160 px² (100.0% of `free_3`, 17.20% of `free_2`).
     - Added `overlaps_with`, `is_alternative_workspace: true`, and strict usage rules to `build/free_zones.json` to prevent LLM planner from treating them as cumulative independent areas.
   - **Debug Overlay Refinement**:
     - Redesigned debug overlay with distinct per-zone color coding (Green for `free_1`, Teal for `free_2`, Amber for `free_3`).
     - Decoupled label positions with high-contrast white pill badges (`free_1` at top-right `(208, 175)`, `free_2` at center-right `(240, 322)`, `free_3` at left `(28, 322)`), eliminating label collision.
     - Added 2-tier legend header card explaining region layers and highlighting that candidate zones are alternative workspaces.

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
