# PW-Annotator — Design Notes

## Phase 5: Annotation Validation, Layout & Synchronization (2026-11-28)

### Key Decisions & Architecture

1. **Decoupled Validation & Layout Engine (`src/validate.py`)**:
   - Implemented `resolve_and_validate(events, regions, zones, transcript)` to handle coordinate resolution, layout calculation, timing adjustments, and spatial collision checks as a pure functional pipeline.
   - Identified and handled both unresolved events and pre-resolved events, ensuring idempotence and never resolving the same coordinates or applying timing offsets twice.

2. **Automated Font Fitting & Vertical Stacking**:
   - For writing events in free zones, dynamically searches font sizes from 26pt down to a 14pt minimum with a 1.3 line-height multiplier.
   - Implemented greedy line wrapping within the available width (`avail_w = zw - 2 * margin_x`).
   - Managed a vertical layout cursor within each free zone to stack consecutive mathematical proof steps top-to-bottom with a paragraph gap.
   - Raises an explicit `ValueError` if text cannot fit within the allocated zone boundaries even at minimum font size, preventing silent clipping.

3. **Audio-Visual Synchronization Offset & Gaps**:
   - Configurable `SYNC_OFFSET = 0.3s`: shifts `t_start = max(0.0, original_t_start - 0.3s)` so annotations appear fractionally before or as the teacher articulates the concept.
   - Preserves `original_t_start` and `original_t_end` for full auditability.
   - Enforced `MIN_EVENT_DURATION = 0.5s` and ceiling checks against audio duration (`70.81s`).
   - Enforced `MIN_WRITE_GAP = 0.15s` between consecutive writing steps to guarantee visual clarity between strokes.

4. **Collision Detection**:
   - Rejects bounding boxes that exceed image boundaries (1024x570) or allocated free-zone perimeters.
   - Verifies pairwise bounding-box intersections, strictly forbidding spatial collisions between distinct writing events while allowing intentional overlaps (e.g. highlight over its target region).

---

## Phase 4: Annotation Planning & Coordinate Resolution (2026-11-28)

### Key Decisions & Architecture

1. **Multimodal LLM Integration & System Prompt**:
   - Integrated Google Gemini via `google-genai` SDK with multimodal context (background slide image, OCR lines and tokens, spatial free-zone metadata, word-level audio transcript).
   - Injected the verbatim `SYSTEM_PROMPT` establishing whiteboard teaching guidelines: highlight givens, write formulas/steps top-to-bottom, circle/tick final answer, maximum 12 events.
   - Designed 3-attempt retry loop that feeds Pydantic validation failures directly back to the model for self-correction.
   - Configurable model via `GEMINI_MODEL` (default `gemini-2.5-flash`) or CLI `--model`.

2. **Schema & Strict Targeting Rules**:
   - Events are strictly bifurcated:
     - Target-based: `highlight`, `underline`, `circle`, `box`, `arrow`, `tick` MUST reference an existing region ID from `regions.json` and CANNOT reference a zone.
     - Zone-based: `write`, `draw` MUST reference a free-zone ID from `free_zones.json` and CANNOT reference a target region.
   - All drawing primitives use a normalized local `[0, 100]` coordinate system. The LLM never calculates or outputs absolute pixel coordinates.
   - Anchor timestamps (`t_start`) are strictly pinned to `transcript.json` word start times via `anchor_word_index`.

3. **Coordinate Resolution Engine**:
   - `resolve_coordinates()` maps target region IDs to reviewed pixel bounding boxes.
   - For zone-based events, maps `[0, 100]` local coordinates proportionally to `[zx1, zy1, zx2, zy2]` in pixel space:
     `px = zx1 + (lx / 100.0) * (zx2 - zx1)`
     `py = zy1 + (ly / 100.0) * (zy2 - zy1)`
   - LLM local coordinates and resolved pixel coordinates are stored cleanly and separately (`resolved_bbox`, `resolved_position`, `resolved_primitives`).

4. **Deterministic Manual Fallback**:
   - Created `build/annotations.manual.json` matching the teacher's exact narration (8 events: Point A highlight, (4,6) highlight, distance formula, substitution, calculation steps, final value, and Option C selection).
   - Run via `--fallback` without calling the API or requiring network access.

---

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
   - **Pairwise Overlap & Compatibility**:
     - `free_1` overlaps `free_2`: Intersection box `[200.0, 305.0, 1000.0, 550.0]`, area 196,000 px² (62.82% of `free_1`, 81.88% of `free_2`). They cannot be used concurrently in this intersecting region.
     - `free_3` is fully contained in `free_2`: `relationship: "subset"`, overlap area 41,160 px² (100.0% of `free_3`, 17.20% of `free_2`).
     - **Disjoint Compatibility**: `free_1` and `free_3` have **0% overlap** (`compatible_with: ["free_3"]` and `["free_1"]` respectively). They can be utilized simultaneously!
     - Expressed usage rules on a pairwise basis in `build/free_zones.json` so non-overlapping combinations are fully permitted.
   - **Debug Overlay Refinement**:
     - Distinct per-zone color coding: Green for `free_1`, Teal for `free_2`, Amber for `free_3`.
     - Non-colliding white pill badges positioned at `(208, 175)` for `free_1`, `(240, 322)` for `free_2`, and `(28, 322)` for `free_3`.
     - Top legend card indicates layer colors and explicitly documents that `free_1` & `free_3` are compatible, while `free_2` overlaps both.

4. **Manual Override Activation**:
   - Created `inputs/regions_override.json` containing the reviewed 5 line-level regions (`r1` through `r5`) and 23 token-level regions (`r1_t1` through `r5_t3`) with full bounding boxes, text, confidence scores, and `parent_id` hierarchy.
   - Verified that `apply_manual_overrides()` correctly ingests and applies these overrides.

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

---

## Phase 6: Humanized Stroke Rendering (2026-11-28)

1. **Hershey Fonts Investigation & Math Fallbacks**:
   - `HersheyFonts.load_default_font('futural')` was selected for its single-stroke vector clarity.
   - Standard ASCII characters, brackets, and arithmetic operators are natively supported by `futural`.
   - Math symbols ($\sqrt{}$, $^2$, subscripts) are absent in standard Hershey fonts:
     * Developed procedural stroke fallback for radical sign $\sqrt{}$ with dynamic radicand overbar spanning.
     * Developed scaled superscript ($58\%$) and subscript offsets for digit glyphs.
   - Added character baseline jitter ($\pm 1.5$ px), rotation ($\pm 2^\circ$), size jitter ($\pm 4\%$), and Chaikin smoothing.
   - Added $40-90$ ms pen-up pauses between characters.

2. **Full Annotation Type Coverage (8 Types)**:
   - Implemented `highlight`, `underline`, `circle`, `box`, `tick`, `arrow`, `write`, `draw`.
   - Rough.js sketchy primitives for diagrams (axes, dashed legs, points, labels).
   - Deterministic PRNG seeded from `SHA-256(event_id)`.

3. **High-Quality Rendering & Compositing**:
   - 2x supersampling ($2048 \times 1140$) downscaled to $1024 \times 570$ via `cv2.INTER_AREA`.
   - Multiply blending for translucent yellow highlighter over slide content.
   - Digital stylus pen cursor tracking the active stroke head, hidden when idle or during pen-up intervals.
   - Generated stress-test video `output/test_all_strokes.mp4` and 8 mid-drawing previews in `output/stroke_previews/`.
   - 52 total unit tests passing in 0.59s.

