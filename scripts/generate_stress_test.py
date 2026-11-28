"""Generate stress test video output/test_all_strokes.mp4 and preview frames.

Demonstrates all 8 supported humanized stroke types:
- highlight (0.0s - 2.0s)
- underline (2.0s - 4.0s)
- circle (4.0s - 6.0s)
- box (6.0s - 8.0s)
- tick (8.0s - 10.0s)
- arrow (10.0s - 12.0s)
- write (12.0s - 14.0s)
- draw (14.0s - 16.0s)
"""

import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
import numpy as np

from src.render import frame

STRESS_TEST_EVENTS = [
    {
        "id": "stress_highlight",
        "type": "highlight",
        "t_start": 0.0,
        "t_end": 2.0,
        "resolved_bbox": [23.0, 49.0, 430.0, 92.0],
        "color": "#FFE500",
        "params": {"alpha": 0.35},
    },
    {
        "id": "stress_underline",
        "type": "underline",
        "t_start": 2.0,
        "t_end": 4.0,
        "resolved_bbox": [446.0, 52.0, 538.0, 91.0],
        "color": "#1E50C8",
        "params": {"stroke_width": 3.0},
    },
    {
        "id": "stress_circle",
        "type": "circle",
        "t_start": 4.0,
        "t_end": 6.0,
        "resolved_bbox": [635.0, 52.0, 717.0, 91.0],
        "color": "#D32F2F",
        "params": {"stroke_width": 3.0},
    },
    {
        "id": "stress_box",
        "type": "box",
        "t_start": 6.0,
        "t_end": 8.0,
        "resolved_bbox": [23.0, 195.0, 159.0, 233.0],
        "color": "#D32F2F",
        "params": {"stroke_width": 3.0},
    },
    {
        "id": "stress_tick",
        "type": "tick",
        "t_start": 8.0,
        "t_end": 10.0,
        "resolved_bbox": [45.0, 195.0, 159.0, 233.0],
        "color": "#2E7D32",
        "params": {"stroke_width": 3.0},
    },
    {
        "id": "stress_arrow",
        "type": "arrow",
        "t_start": 10.0,
        "t_end": 12.0,
        "resolved_bbox": [165.0, 205.0, 265.0, 235.0],
        "start": [165.0, 214.0],
        "end": [265.0, 226.0],
        "color": "#D32F2F",
        "params": {"stroke_width": 3.0},
    },
    {
        "id": "stress_write",
        "type": "write",
        "t_start": 12.0,
        "t_end": 14.0,
        "text": "d = √[(x₂ - x₁)² + (y₂ - y₁)²] = 5",
        "resolved_bbox": [240.0, 440.0, 850.0, 480.0],
        "resolved_position": [240.0, 440.0],
        "font_size": 24.0,
        "line_height": 31.2,
        "color": "#191919",
        "params": {"stroke_width": 2.8},
    },
    {
        "id": "stress_draw",
        "type": "draw",
        "t_start": 14.0,
        "t_end": 16.0,
        "resolved_zone_bbox": [520.0, 140.0, 940.0, 410.0],
        "color": "#191919",
        "params": {"stroke_width": 2.8},
        "primitives": [
            # 1. Coordinate axes
            {"type": "axis", "x1": 15.0, "y1": 82.0, "x2": 92.0, "y2": 82.0},
            {"type": "axis", "x1": 18.0, "y1": 85.0, "x2": 18.0, "y2": 12.0},
            {"type": "label", "x": 93.0, "y": 80.0, "text": "x"},
            {"type": "label", "x": 14.0, "y": 10.0, "text": "y"},
            # 2. Points A and B with cleanly separated labels
            {"type": "point", "x": 34.0, "y": 64.0},
            {"type": "label", "x": 19.0, "y": 68.0, "text": "A(1,2)"},
            {"type": "point", "x": 67.0, "y": 20.0},
            {"type": "label", "x": 70.0, "y": 16.0, "text": "B(4,6)"},
            # 3. Visibly dashed right-triangle legs (exact 3:4 aspect ratio)
            {"type": "line", "x1": 34.0, "y1": 64.0, "x2": 67.0, "y2": 64.0, "dashed": True},
            {"type": "line", "x1": 67.0, "y1": 64.0, "x2": 67.0, "y2": 20.0, "dashed": True},
            # Right-angle corner indicator
            {"type": "line", "x1": 63.0, "y1": 64.0, "x2": 63.0, "y2": 59.0},
            {"type": "line", "x1": 63.0, "y1": 59.0, "x2": 67.0, "y2": 59.0},
            # 4. Side labels 3 and 4 close to legs without overlap
            {"type": "label", "x": 49.0, "y": 72.0, "text": "3"},
            {"type": "label", "x": 72.0, "y": 42.0, "text": "4"},
            # 5. Hypotenuse
            {"type": "line", "x1": 34.0, "y1": 64.0, "x2": 67.0, "y2": 20.0},
            # 6. Hypotenuse label 5 clearly positioned
            {"type": "label", "x": 44.0, "y": 36.0, "text": "5"},
        ],
    },
]


def main():
    os.makedirs("output/stroke_previews", exist_ok=True)
    bg_path = "inputs/background.png"
    bg_bgr = cv2.imread(bg_path)
    if bg_bgr is None:
        print(f"Error loading {bg_path}", file=sys.stderr)
        sys.exit(1)

    bg_rgb = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2RGB)
    h, w, _ = bg_rgb.shape

    # 1. Extract mid-drawing frames for each of the 8 stroke types
    preview_targets = [
        ("highlight.png", 1.0),
        ("underline.png", 3.0),
        ("circle.png", 5.0),
        ("box.png", 7.2),
        ("tick.png", 9.1),
        ("arrow.png", 11.0),
        ("write.png", 13.1),
        ("draw.png", 15.2),
    ]

    print("[1/2] Generating 8 mid-drawing preview frames...")
    for filename, t_val in preview_targets:
        out_frame, pen_state = frame(t_val, STRESS_TEST_EVENTS, bg_rgb, return_pen_state=True)
        out_bgr = cv2.cvtColor(out_frame, cv2.COLOR_RGB2BGR)
        out_file = os.path.join("output/stroke_previews", filename)
        cv2.imwrite(out_file, out_bgr)
        print(f"  ✓ Saved {out_file} at t={t_val:.2f}s (Pen: {pen_state is not None})")

    # 2. Render 16.0-second stress-test video at 30 FPS
    output_video = "output/test_all_strokes.mp4"
    fps = 30
    duration = 16.0
    total_frames = int(duration * fps)

    print(f"[2/2] Rendering video: {output_video} ({duration}s @ {fps}fps = {total_frames} frames)...")

    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{w}x{h}",
        "-pix_fmt", "rgb24",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "medium",
        "-crf", "18",
        "-t", f"{duration:.3f}",
        output_video,
    ]

    process = subprocess.Popen(
        ffmpeg_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    t0 = time.time()
    for frame_i in range(total_frames):
        t_sec = frame_i / float(fps)
        rendered_rgb = frame(t_sec, STRESS_TEST_EVENTS, bg_rgb)
        process.stdin.write(rendered_rgb.tobytes())

        if (frame_i + 1) % 60 == 0 or frame_i == total_frames - 1:
            pct = int((frame_i + 1) / total_frames * 100)
            elapsed = time.time() - t0
            cur_fps = (frame_i + 1) / max(0.001, elapsed)
            print(f"    Frame {frame_i+1:3d}/{total_frames} ({pct:3d}%) | t={t_sec:5.2f}s | {cur_fps:.1f} fps")

    process.stdin.close()
    process.wait()
    total_time = time.time() - t0
    print(f"✓ Video successfully generated: {output_video} in {total_time:.2f}s ({total_frames/total_time:.1f} fps)")


if __name__ == "__main__":
    main()
