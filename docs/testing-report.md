# Compatibility and Testing Report

## Executive Summary
This report details the execution environment, package compatibility, and testing results for the **PW-Annotator** project, including the minimal rendering pipeline, audio transcription engine, and Phase 3 image analysis & spatial free-zone detection.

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

## 2. Phase 5 Annotation Validation & Layout Verification

### Test Suite Execution (`tests/test_validate.py`)
- **Target Resolution**: Verified accurate bounding-box mapping from region IDs.
- **Zone Placement & Layout**: Confirmed writing text positioning inside allocated free zones.
- **Text Fitting & Wrapping**: Verified line-wrapping and progressive font shrinking (1.3 line-height multiplier).
- **Overflow Detection**: Verified clear `ValueError` when text exceeds boundaries at minimum font size.
- **Vertical Stacking & Collision Detection**: Confirmed that consecutive write events stack vertically without overlap, and overlapping write boxes or write-target collisions are rejected.
- **Timing Synchronization**: Verified single-application 0.3s sync offset, zero clamping, and audio duration ceiling checks.
- **Writing Gap Guarantee**: Tested 0.15s minimum gap enforcement between consecutive writing events.
- **Image Boundaries**: Confirmed rejection of bounding boxes outside 1024x570.

Total tests across project: **41 tests passing in 0.36s**.

---

## 3. Phase 4 Annotation Planning Verification

### Test Suite Execution (`tests/test_planner.py`)
- **Event Schema Acceptance**: Verified valid target-based (`highlight`, `tick`) and zone-based (`write`, `draw`) events.
- **Structural Rejections**: Tested rejection of invalid event types, duplicate event IDs, and missing target/zone fields.
- **Transcript Synchronization**: Verified that `anchor_word_index` bounds are strictly checked and `t_start` matches the triggering word timestamp.
- **Coordinate Mapping**: Tested exact proportional transformation from local `[0, 100]` zone coordinates to absolute slide pixel coordinates.
- **Drawing Primitives**: Validated schema for `line`, `circle`, `label`, `point`, `axis`, and `polygon`.
- **Constraint Enforcement**: Confirmed rejection when event count exceeds the 12-event ceiling.
- **Offline Fallback & Error Handling**: Confirmed `--fallback` loads `build/annotations.manual.json` and produces complete `build/annotations.json` without API calls. Malformed and non-existent fallback files raise clear exceptions.
- **Gemini Multimodal Mock**: Verified automated 3-attempt retry loop recovers from malformed model responses.

Total tests across project: **26 tests passing in 1.02s**.

---

## 3. Phase 3 Image Analysis, OCR & Free-Zone Detection

### OCR Line-Level Detections (`build/regions.json`)
| ID | Text | Bounding Box `[x1, y1, x2, y2]` | Confidence |
|---|---|---|---|
| `r1` | Find the distance between the points A (1, 2) and (4,6). | `[23.0, 49.0, 717.0, 92.0]` | 0.697 |
| `r2` | (A) 3 units | `[23.0, 111.0, 159.0, 147.0]` | 0.995 |
| `r3` | (B) 4 units | `[23.0, 153.0, 159.0, 189.0]` | 0.879 |
| `r4` | (C) 5 units | `[23.0, 195.0, 159.0, 233.0]` | 0.766 |
| `r5` | (D) 6 units | `[23.0, 237.0, 161.0, 275.0]` | 0.992 |

### Token-Level Decomposition
- Total tokens: 23 individual word/symbol bounding boxes with parent linkage (`r1_t1` through `r1_t11`, `r2_t1` through `r2_t3`, etc.).
- Expressions like `A`, `(1,`, `2)`, and `(4,6).` have dedicated sub-line bounding boxes for fine-grained highlighting.

### Spatial Free Zones (`build/free_zones.json`)
| ID | Contextual Hint | Area (px²) | Bounding Box `[x1, y1, x2, y2]` | Description |
|---|---|---|---|---|
| `free_1` | `right_of_options` | 312,000 | `[200.0, 160.0, 1000.0, 550.0]` | Primary mathematical proof workspace |
| `free_2` | `bottom_spanning_workspace` | 239,365 | `[23.0, 305.0, 1000.0, 550.0]` | Full-width bottom workspace |
| `free_3` | `below_options` | 41,160 | `[23.0, 305.0, 191.0, 550.0]` | Note/check workspace below Option (D) |

### Logo & Watermark Handling
- **Logo No-Go Zone**: `[840.0, 0.0, 1024.0, 150.0]` in top-right corner; strictly excluded from free zones.
- **Faint Watermark**: Filtered via confidence threshold (`conf < 0.50`) and pixel intensity; remains part of free writable canvas.

### Unit Test Execution (`tests/`)
```text
test_debug_overlay_created_and_valid ... ok
test_free_zones_properties ... ok
test_image_loading_and_dimensions ... ok
test_manual_override_behavior ... ok
test_regions_json_structure_and_ids ... ok
test_audio_conversion_duration ... ok
test_transcript_json_schema ... ok
test_transcription_coverage_not_truncated ... ok
test_validate_transcript_raises_on_invalid_data ... ok
test_word_timestamps_validity ... ok
Ran 10 tests in 0.184s - OK
```

---

## 3. Phase 2 Audio Transcription Verification

- **Audio Preprocessing**: FFmpeg conversion to 16 kHz mono WAV (`build/audio_16k_mono.wav`). Duration delta: $< 20\mu\text{s}$.
- **Language Detection**: `en` (0.9495 confidence).
- **Total Words**: 159 words, 11 segments. Speech coverage: 98.6%.

---

## 4. Minimal Renderer Pipeline Verification (`output/test.mp4`)

- **Video Resolution**: 1920x1080 (padded without distortion).
- **Framerate**: 30 FPS.
- **Audio Stream**: Preserved 48 kHz stereo bitstream.

---

## 5. Phase 6 Humanized Stroke & Rendering Verification

### Stress-Test Video (`output/test_all_strokes.mp4`)
Verified via `ffprobe -v error -show_format -show_streams output/test_all_strokes.mp4`:
- **Dimensions**: `1024 x 570` (progressive, no distortion).
- **Framerate**: `30.00` FPS (`r_frame_rate=30/1`).
- **Duration**: `16.000000` seconds (`nb_frames=480`).
- **Video Codec**: H.264 / AVC (`avc1`, High Profile, Level 3.1).
- **Pixel Format**: `yuv420p`.

### Mid-Drawing Preview PNGs (`output/stroke_previews/`)
Inspected and verified at $1024 \times 570 \times 3$:
1. `highlight.png` ($t=1.00$s): Translucent yellow marker sweep with edge wobble and active pen cursor at $(226.5, 69.9)$.
2. `underline.png` ($t=3.00$s): Hand-drawn blue underline with tilt and active pen cursor at $(493.0, 94.6)$.
3. `circle.png` ($t=5.00$s): Red ellipse encircling target with crossing endpoints and pen cursor at $(645.1, 91.9)$.
4. `box.png` ($t=7.20$s): 4-sided irregular hand-drawn box with corner overshoots and pen cursor at $(137.8, 237.8)$.
5. `tick.png` ($t=9.10$s): Teacher checkmark with upward flick in progress and pen cursor at $(32.3, 215.2)$.
6. `arrow.png` ($t=11.00$s): Curved arrow shaft with arrowhead in progress and pen cursor at $(236.7, 214.7)$.
7. `write.png` ($t=13.10$s): Single-stroke handwriting $d = \sqrt{(x_2 - x_1)^2 + (y_2 - y_1)^2} = 5$ with active pen cursor at $(513.1, 448.7)$.
8. `draw.png` ($t=15.20$s): Refined coordinate axes, points $A(1,2)$, $B(4,6)$, visibly dashed right-triangle legs with exact $3:4$ ratio, side labels $3, 4$, hypotenuse, and label $5$ with active pen cursor.

### Unit Test Execution (`tests/test_strokes.py`)
```text
test_all_supported_annotation_types_generate_paths ... ok
test_different_seeds_produce_variations ... ok
test_dimensions_preserved_after_supersampling ... ok
test_highlight_transparency_and_non_destructive ... ok
test_identical_seed_produces_identical_paths ... ok
test_paths_contain_finite_coordinates ... ok
test_pen_cursor_follows_stroke_head ... ok
test_pen_cursor_hidden_when_idle ... ok
test_pen_up_pauses_respected ... ok
test_progressive_reveal_partial_lengths ... ok
test_stroke_points_within_reasonable_boundaries ... ok
Ran 11 new stroke tests (+ 41 existing Phase 1-5 tests = 52 total) in 0.568s - OK
```
