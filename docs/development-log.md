# Development Log

## 2026-11-28 — Phase 5: Annotation Validation, Spatial Layout & Synchronization

### Activities & Deliverables
- **Validation Engine (`src/validate.py`)**:
  - Implemented `resolve_and_validate(events, regions, zones, transcript)` validating input plans from Phase 4 without redundant coordinate resolution.
  - Implemented progressive font size calculation (starting at 26pt down to 14pt floor) with a 1.3 line-height multiplier and automatic line-wrapping.
  - Implemented vertical layout cursor per free zone to stack consecutive mathematical proof steps from top to bottom with zero spatial collisions.
  - Implemented configurable `SYNC_OFFSET` (0.3s) applied exactly once with `original_t_start` preservation and safe clamp at 0.0s.
  - Enforced `MIN_EVENT_DURATION` (0.5s) and `MIN_WRITE_GAP` (0.15s between consecutive writing events).
  - Implemented spatial collision verification checking image bounds, zone boundary containment, and pairwise non-overlap rules.
  - Emitted validated output to `build/annotations.resolved.json` containing complete font sizes, line layouts, and resolved pixel coordinates.

- **Automated Test Suite (`tests/test_validate.py`)**:
  - Implemented 15 comprehensive unit tests covering target resolution, free-zone resolution, text wrapping/fitting, overflow errors, vertical stacking, collision detection, highlight allowances, unintended collision rejection, sync offset, single-application idempotence, negative clamping, audio duration bounds, consecutive write gaps, image boundaries, and resolved JSON schema.
  - Project-wide test suite: 41 passing tests in 0.36s.

---

## 2026-11-28 — Phase 4: Annotation Planning & Coordinate Resolution

### Activities & Deliverables
- **Multimodal LLM Integration (`src/planner.py`)**:
  - Implemented Gemini API multimodal integration via `google-genai` SDK (`genai.Client`).
  - Inputs payload: `inputs/background.png`, line/token OCR regions (`build/regions.json`), free zones with pairwise compatibility (`build/free_zones.json`), and word-level timestamps (`build/transcript.json`).
  - Implemented 3-attempt automated retry loop feeding Pydantic validation errors back to the model if schema constraints fail.
  - Model name is fully configurable via CLI `--model` or `GEMINI_MODEL` environment variable (default `gemini-2.5-flash`).

- **Pydantic Event Schema & Validation**:
  - Supported event types: `highlight`, `underline`, `circle`, `box`, `arrow`, `write`, `draw`, `tick`.
  - Enforced strict ID-based targeting:
    - Target-based events (`highlight`, `tick`, etc.) require `target` from `regions.json` and forbid `zone`.
    - Zone-based events (`write`, `draw`) require `zone` from `free_zones.json` and forbid `target`.
  - Enforced chronological constraints: `t_end > t_start`, `anchor_word_index` bounds check, and `t_start` matching transcript word start timestamp.
  - Enforced event count limit of at most 12 events.
  - Drawing primitives supported in local `[0, 100]` coordinate system: `line`, `circle`, `label`, `point`, `axis`, `polygon`.

- **Coordinate Resolution Engine**:
  - Implemented `resolve_coordinates()`: converts relative/local references into absolute pixel bounding boxes (`resolved_bbox`, `resolved_position`, `resolved_primitives`).
  - Target-based events map directly to OCR region bounding boxes.
  - Zone-based events proportionally project local `[0, 100]` coordinates into the target free-zone pixel coordinates without altering original LLM outputs.

- **Offline Manual Fallback (`--fallback`)**:
  - Created `build/annotations.manual.json` containing 8 teacher solution steps matching transcript narration.
  - Validates and resolves identically to the LLM pipeline without requiring network access or API credentials.

- **Automated Test Suite (`tests/test_planner.py`)**:
  - Implemented 14 test cases covering valid events, invalid types, duplicate IDs, missing target/zone, anchor word timestamp alignment, coordinate resolution, primitive validation, >12 event rejection, manual fallback execution, malformed file handling, and Gemini mock retry loop.
  - Full test suite: 26 tests passing in 1.02s.

---

## 2026-11-28 — Phase 3: Image Analysis, OCR & Free-Zone Detection

### Activities & Deliverables
- **OCR Extraction & Hierarchical Grouping (`src/analyze_image.py`)**:
  - Implemented EasyOCR processing on `inputs/background.png` (1024x570).
  - Organized detections into a two-level hierarchy:
    - **Line-level regions** (`r1` to `r5`): 1 question statement and 4 multiple-choice options.
    - **Token-level regions** (`r1_t1` to `r1_t11`, `r2_t1` to `r2_t3`, etc.): individual word and mathematical symbol bounding boxes linked to parent line IDs.
  - Preserved original OCR text and confidence scores without silent alteration.
  - Exported structured hierarchy to `build/regions.json`.

- **Watermark & Logo Handling**:
  - **Faint Watermark**: Filtered out background watermark noise (`conf < 0.50`, intensity $>200$) so it is treated as transparent writing canvas, not an obstacle.
  - **Logo No-Go Zone**: Defined a protected boundary for the top-right PhysicsWallah logo (`[840.0, 0.0, 1024.0, 150.0]`) exposed as a configurable parameter (`logo_bbox`). Free writing zones are strictly prohibited from overlapping this area.

- **Free-Zone Spatial Detection (`build/free_zones.json`)**:
  - Generated an obstacle mask combining dilated text boxes (30px safety margin) and the logo no-go zone.
  - Computed candidate rectangular annotation zones with contextual hints:
    - `free_1`: `right_of_options` (`[200.0, 160.0, 1000.0, 550.0]`, area: 312,000 px²) — main mathematical solution workspace.
    - `free_2`: `bottom_spanning_workspace` (`[23.0, 305.0, 1000.0, 550.0]`, area: 239,365 px²) — full-width bottom space.
    - `free_3`: `below_options` (`[23.0, 305.0, 191.0, 550.0]`, area: 41,160 px²) — left-aligned column directly below Option (D).
  - Sorted candidates by descending area.

- **Manual Region Override Support**:
  - Implemented `apply_manual_overrides()` supporting `inputs/regions_override.json` for replacing or extending regions without duplicate IDs.
  - *Per project instructions, deferred creation of the final manual override file pending user review of the visual debug overlay.*

- **Debug Overlay Visualization (`build/debug_overlay.png`)**:
  - Rendered high-contrast color-coded debug image:
    - Blue outlines for line-level regions.
    - Magenta outlines for token-level regions.
    - Semi-transparent green shaded boxes for candidate free zones.
    - Semi-transparent red shaded box for the logo no-go zone.
    - Top legend and readable typography.

- **Automated Test Suite (`tests/test_analyze_image.py`)**:
  - 5 new unit tests added covering image dimensions, line/token hierarchy, unique IDs, override behavior, free-zone bounds/sorting, and logo exclusion.
  - Total test suite: 10 tests passed in 0.18s.

---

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
  - **Auto-Detection**: Detected language `en` with probability `0.9495`.
  - **Hindi Run (`language="hi"`)**: Evaluated full transcription with Hindi forced. Result: Whisper forced Devanagari script for the English discourse marker *"So"* as *"तो"*, while leaving 98% of the rest of the text in Roman English.
  - **Decision**: Selected `en` (English). The teacher is speaking Indian English with standard English mathematical terminology (*"square root of"*, *"minus"*, *"whole square"*). The English transcript is 100% coherent and matches the slide text.

- **Validation & Output (`build/transcript.json`)**:
  - Total segments: 11
  - Total words: 159 words with start/end timestamps
  - First word: *"Hello"* at `0.530s`
  - Final word: *"you."* at `69.790s`
  - Speech coverage: `98.6%` (last `1.02s` is natural trailing silence after *"thank you"*)
  - Rigorous validator checks: non-negative timestamps, monotonic ordering, non-empty text, duration bounds.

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
  - Filter graph scales and pads to 1920x1080 without geometric distortion.
  - Audio muxing via stream copy (`-c:a copy`) preserving exact 48kHz stereo bitstream.
  - Total video duration set to audio duration + 1.0s (71.80s).

---

## 2026-11-28 — Phase 6: Humanized Stroke Rendering & Dynamic Stylus Animation

### Overview & Architecture
Upgraded `src/strokes.py` and `src/render.py` to transform rigid geometric annotations into fluid, hand-drawn vector paths mimicking a teacher writing on a digital whiteboard.

### 1. Vector Stroke Engine (`src/strokes.py`)
- **True Single-Stroke Handwriting**:
  - Leveraged `HersheyFonts` (`futural` font) yielding clean vector paths rather than standard filled computer font glyphs.
  - Built procedural vector fallbacks for mathematical symbols absent in standard Hershey fonts:
    * Radical sign ($\sqrt{}$): dynamic check-like hook followed by an overbar spanning the length of the radicand expression.
    * Superscripts ($^2$): scaled to 58% and translated upwards by $-0.45 \times \text{font\_size}$.
    * Subscripts ($_{1}, _{2}, _{3}, _{4}$): scaled to 58% and translated downwards by $+0.25 \times \text{font\_size}$.
    * Preserved all ASCII math operators ($+, -, =, (, ), [, ]$, etc.).
  - Organic humanization: per-character baseline jitter ($\pm 1.5$ px), rotation jitter ($\pm 2.0^\circ$), and scale variation ($\pm 4\%$).
  - Smooth curvature: applied Chaikin's corner-cutting algorithm.
  - Inter-character pen-up pauses: $40$ to $90$ ms.

- **Supported Annotation Types**:
  - `highlight`: wide translucent yellow marker ($\alpha \approx 0.35$), low-frequency edge wobble ($\pm 1.5$ px), rounded ends, 6 px lateral extension.
  - `underline`: hand-drawn stroke with tilt ($\pm 1.5^\circ$), natural wobble, thickness $2-4$ px, optional second accent stroke.
  - `circle`: hand-drawn ellipse around target box with padding, begins at pseudo-random angle, continues $15\%$ beyond full revolution ($2.3\pi$) with crossing endpoints and radius jitter.
  - `box`: 4-stroke slightly irregular rectangle with subtle corner overshoots ($3-5$ px) and pen-up delays.
  - `tick`: two-stroke teacher checkmark (short descending section, steep upward flick).
  - `arrow`: curved shaft followed by two short arrowhead wings.
  - `write`: multi-line single-stroke handwritten equations.
  - `draw`: rough.js style sketchy primitives (axes, points, dashed triangle legs, side labels, hypotenuse) with double-strokes and endpoint jitter.

- **Deterministic Seeding**:
  - All organic randomness seeded strictly from `SHA-256(event["id"])`, ensuring frame-identical reproducibility across runs.

### 2. High-Fidelity Rendering Pipeline (`src/render.py`)
- **Anti-Aliasing & Supersampling**:
  - Frames rendered at 2x supersampling resolution ($2048 \times 1140$) in Cairo ARGB32.
  - Downscaled to target $1024 \times 570$ using OpenCV area interpolation (`cv2.INTER_AREA`), achieving subpixel smoothness with zero edge aliasing.
- **Progressive Reveal & Timing**:
  - Computed progressive reveal using cumulative Euclidean path length rather than point counts.
  - Cubic smoothstep acceleration/deceleration (`ease_in_out`).
  - Active pen-up pause awareness: hides pen indicator and halts drawing during character and stroke transitions.
- **Stylus Pen-Tip Indicator**:
  - Renders a multi-layered digital stylus nib (outer halo, body bead, specular glint) precisely at the head of the active stroke.
  - Disappears cleanly when drawing is idle or during pen-up intervals.
- **Multiply Layer Blending**:
  - Highlights blended via multiply formula: $B_{out} = B_{orig} \times (1 - \alpha) + (B_{orig} \times C_{yellow} / 255) \times \alpha$.
  - Slide text underneath remains 100% black and sharp without fading or obscuration.

### 3. Stress-Test Video & Visual Previews
- Generated `output/test_all_strokes.mp4` ($16.0$s, 30 FPS, $1024 \times 570$, 480 frames, H.264).
- Extracted 8 mid-drawing preview frames capturing the active pen cursor into `output/stroke_previews/`:
  `highlight.png`, `underline.png`, `circle.png`, `box.png`, `tick.png`, `arrow.png`, `write.png`, `draw.png`.

---

## 2026-11-28 — Phase 6: Visual Refinement (Second Pass)

### Visual Improvements & Polish
1. **Mathematical Handwriting**:
   - Operator breathing room: added dedicated horizontal padding around `=`, `+`, and `-` operators to eliminate crowded math glyphs.
   - Brackets enclosure: added $1.15\times$ vertical stretch to brackets `[` and `]` so expressions with exponents ($^2$) sit comfortably inside without collision.
   - Dynamic stroke thickness: downstrokes are rendered slightly firmer ($3.0-3.2$ px) while crossbars and ascenders are slightly lighter ($2.6-2.8$ px).
   - Radical sign $\sqrt{}$: refined the radical check hook geometry and added a subtle terminal downward flick at the end of the overbar.
   - Superscripts and subscripts: refined scaling ($56\%$) and baseline shifts ($-12.5$ for $^2$, $+5.5$ for subscripts), ensuring clean vertical clearance under the radical overbar.

2. **Coordinate Diagram & Geometry**:
   - Layout zone repositioned to `[520.0, 140.0, 940.0, 410.0]` in the upper-right quadrant, avoiding the central watermark and providing spacious breathing room above the lower proof steps.
   - Geometrically accurate $(3, 4, 5)$ right triangle: $\Delta x = 33$, $\Delta y = 44$, giving an exact $\Delta y / \Delta x = 4/3 = 1.3333$ aspect ratio and hypotenuse $55$ ($5$ units).
   - Dashed legs: rendered with Cairo's native `[8.0, 6.0]` dash pattern for crisp, visible dashed lines.
   - Point labels cleanly separated from point markers ($A(1,2)$ offset to the left, $B(4,6)$ offset to the top-right).
   - Side labels $3$ and $4$ placed close to their respective legs without overlap.
   - Hypotenuse label $5$ clearly positioned above the hypotenuse.

3. **Arrow & Box**:
   - Arrow: smooth parabolic bow along the shaft with arrowhead wings meeting seamlessly at the tip without overshoot.
   - Box: added natural multi-point edge waviness with organic corner overshoots ($3-5$ px) while preserving rectangular clarity.

4. **Pen Cursor**:
   - Added clean pen-lift within the final 15 ms of each stroke ($norm\_u \ge 0.985$) so the cursor does not linger at the end of completed strokes.
   - Fully disappears during inter-character and inter-stroke pen-up pauses.


