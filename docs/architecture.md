# PW-Annotator Architecture

## System Overview

PW-Annotator transforms static slide backgrounds and teacher narration audio into high-engagement educational videos featuring synchronized hand-drawn handwriting, highlights, underlines, callouts, and diagrams.

## Pipeline Architecture

```
                    ┌─────────────────────────┐
                    │      inputs/audio       │
                    └───────────┬─────────────┘
                                │
                                ▼
                    ┌─────────────────────────┐
                    │      transcribe.py      │
                    │    (faster-whisper)     │
                    │ Word-level Timestamps   │
                    └───────────┬─────────────┘
                                │
   ┌──────────────────────┐     │ transcript.json
   │  inputs/background   │     │
   └──────────┬───────────┘     │
              │                 │
              ▼                 │
   ┌──────────────────────┐     │
   │   analyze_image.py   │     │
   │      (EasyOCR)       │     │
   │ Text Bounding Boxes  │     │
   │    Free-Zone Map     │     │
   └──────────┬───────────┘     │
              │                 │
              │ regions.json    │
              │                 ▼
              └────────►┌─────────────────────────┐
                        │       planner.py        │
                        │    (LLM / Gemini API)   │
                        │  Timed Annotation Plan  │
                        └───────────┬─────────────┘
                                    │ annotations.json
                                    ▼
                        ┌─────────────────────────┐
                        │       validate.py       │
                        │   (Pydantic Validator)  │
                        │ Collision & Time Checks │
                        └───────────┬─────────────┘
                                    │ validated annotations
                                    ▼
                        ┌─────────────────────────┐
                        │      render.py          │
                        │      strokes.py         │
                        │ (PyCairo frame(t) draw) │
                        └───────────┬─────────────┘
                                    │ video frame stream
                                    ▼
                        ┌─────────────────────────┐
                        │         FFmpeg          │
                        │ Frame encode + Audio mux│
                        └───────────┬─────────────┘
                                    │
                                    ▼
                        ┌─────────────────────────┐
                        │    output/final.mp4     │
                        └─────────────────────────┘
```

## Core Architectural Principles

1. **Deterministic Rendering Decoupled from LLM Logic**:
   - The LLM outputs a strictly typed declarative JSON script (`annotations.json`).
   - The LLM **never** renders pixels or makes raster calculations directly.
   - The renderer (`render.py`) executes this script deterministically: given identical input and timestamp $t$, it draws the exact same frame.
   - Any aesthetic correction or timing tweak requires only editing a single JSON line without re-prompting the LLM.

2. **Spatial Awareness & Free-Zone Mapping**:
   - The slide OCR step parses text bounding boxes (the question statement, options A–D, branding headers).
   - The remaining area is converted to an unallocated "free-zone map", guaranteeing that handwritten steps and diagrams never collide with slide typography.

3. **Temporal Synchronization**:
   - Audio is transcribed with word-level start and end timestamps.
   - Each annotation action (e.g. underline $(1,2)$, write formula, box option C) has an explicit `[start_time, end_time]` mapped directly to the narration audio timeline.

4. **Humanized Stroke Generation (`strokes.py`)**:
   - Avoids robotic straight vectors.
   - Uses parameterized Bezier curves with micro-jitter (Gaussian/Perlin noise) to mimic pen-tip friction and human arm movement.
   - Progressive stroke tracing across duration $\Delta t = t_{end} - t_{start}$ gives the illusion of a live teacher writing in real time.
