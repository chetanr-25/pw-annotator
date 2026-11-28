"""Command-line interface for PW-Annotator."""

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
import numpy as np

from src.render import frame
from src.schema import AnnotationPlan


def get_audio_duration(audio_path: str) -> float:
    """Extract audio duration in seconds using ffprobe / PyAV."""
    if not os.path.isfile(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    # Try PyAV first
    try:
        import av
        with av.open(audio_path) as container:
            if container.streams.audio:
                stream = container.streams.audio[0]
                if stream.duration is not None and stream.time_base is not None:
                    return float(stream.duration * stream.time_base)
            if container.duration is not None:
                return float(container.duration) / 1_000_000.0
    except Exception:
        pass

    # Fallback to ffprobe
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        audio_path,
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode == 0 and result.stdout.strip():
        return float(result.stdout.strip())

    raise RuntimeError(f"Failed to determine audio duration for: {audio_path}")


def scale_event_data_if_needed(raw_data: Any, target_w: int, target_h: int) -> Tuple[Any, float, float]:
    """Scale annotation coordinates if the events JSON was planned for different dimensions or uses normalized coords."""
    events_list = raw_data.get("events", []) if isinstance(raw_data, dict) else (raw_data if isinstance(raw_data, list) else [])
    src_dims = raw_data.get("image_dimensions", {}) if isinstance(raw_data, dict) else {}
    src_w = float(src_dims.get("width", target_w))
    src_h = float(src_dims.get("height", target_h))

    sx = float(target_w) / max(1.0, src_w)
    sy = float(target_h) / max(1.0, src_h)

    needs_scale = (abs(sx - 1.0) > 1e-4 or abs(sy - 1.0) > 1e-4)

    scaled_events = []
    for ev in events_list:
        ev_copy = copy.deepcopy(ev)
        box = ev_copy.get("bbox") or ev_copy.get("resolved_bbox")
        if box and len(box) == 4:
            # Check if normalized in [0, 1]
            if all(0.0 <= float(v) <= 1.0 for v in box) and (box[2] > box[0] or box[3] > box[1]):
                ev_copy["bbox"] = [
                    round(float(box[0]) * target_w, 1),
                    round(float(box[1]) * target_h, 1),
                    round(float(box[2]) * target_w, 1),
                    round(float(box[3]) * target_h, 1),
                ]
                ev_copy["resolved_bbox"] = copy.deepcopy(ev_copy["bbox"])
            elif needs_scale:
                ev_copy["bbox"] = [
                    round(float(box[0]) * sx, 1),
                    round(float(box[1]) * sy, 1),
                    round(float(box[2]) * sx, 1),
                    round(float(box[3]) * sy, 1),
                ]
                ev_copy["resolved_bbox"] = copy.deepcopy(ev_copy["bbox"])

        if needs_scale:
            if "resolved_target_bbox" in ev_copy and ev_copy["resolved_target_bbox"]:
                tb = ev_copy["resolved_target_bbox"]
                ev_copy["resolved_target_bbox"] = [round(tb[0] * sx, 1), round(tb[1] * sy, 1), round(tb[2] * sx, 1), round(tb[3] * sy, 1)]
            if "resolved_zone_bbox" in ev_copy and ev_copy["resolved_zone_bbox"]:
                zb = ev_copy["resolved_zone_bbox"]
                ev_copy["resolved_zone_bbox"] = [round(zb[0] * sx, 1), round(zb[1] * sy, 1), round(zb[2] * sx, 1), round(zb[3] * sy, 1)]
            if "resolved_position" in ev_copy and ev_copy["resolved_position"]:
                pos = ev_copy["resolved_position"]
                ev_copy["resolved_position"] = [round(pos[0] * sx, 1), round(pos[1] * sy, 1)]
            if "font_size" in ev_copy:
                ev_copy["font_size"] = round(ev_copy["font_size"] * sy, 1)
            if "line_height" in ev_copy:
                ev_copy["line_height"] = round(ev_copy["line_height"] * sy, 1)
            if "resolved_primitives" in ev_copy and isinstance(ev_copy["resolved_primitives"], list):
                for prim in ev_copy["resolved_primitives"]:
                    if "points" in prim and isinstance(prim["points"], list):
                        prim["points"] = [[round(p[0] * sx, 1), round(p[1] * sy, 1)] for p in prim["points"]]
                    if "position" in prim and isinstance(prim["position"], (list, tuple)):
                        prim["position"] = [round(prim["position"][0] * sx, 1), round(prim["position"][1] * sy, 1)]
                    if "thickness" in prim:
                        prim["thickness"] = round(prim["thickness"] * ((sx + sy) / 2.0), 1)
                    if "font_size" in prim:
                        prim["font_size"] = round(prim["font_size"] * sy, 1)

        scaled_events.append(ev_copy)

    if isinstance(raw_data, dict):
        result_data = copy.deepcopy(raw_data)
        result_data["events"] = scaled_events
        result_data["image_dimensions"] = {"width": target_w, "height": target_h}
        return result_data, sx, sy
    return scaled_events, sx, sy


def render_video(
    events_path: str,
    output_path: str,
    background_path: str = "inputs/background.png",
    audio_path: str = "inputs/audio.mpeg",
    fps: int = 30,
    target_w: int = 1920,
    target_h: int = 1080,
) -> None:
    """Render annotations on background synchronized to audio and pipe to FFmpeg."""
    print("=" * 60)
    print("PW-Annotator: Minimal End-to-End Rendering Pipeline")
    print("=" * 60)

    # 1. Validate input files
    if not os.path.isfile(background_path):
        raise FileNotFoundError(f"Background image not found: {background_path}")
    if not os.path.isfile(events_path):
        raise FileNotFoundError(f"Annotations JSON file not found: {events_path}")
    if not os.path.isfile(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    # Ensure output directory exists
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    # 2. Load background image
    bgr = cv2.imread(background_path)
    if bgr is None:
        raise ValueError(f"Failed to load background image: {background_path}")
    background = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    bg_h, bg_w, _ = background.shape
    print(f"[1/5] Loaded background image: {background_path}")
    print(f"      Original Dimensions: {bg_w} x {bg_h} (Aspect Ratio: {bg_w/bg_h:.4f})")

    # 3. Load and validate events
    with open(events_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)
    scaled_data, sx, sy = scale_event_data_if_needed(raw_data, bg_w, bg_h)
    plan = AnnotationPlan.from_data(scaled_data)
    print(f"[2/5] Loaded and validated {len(plan.events)} event(s) from {events_path}")
    if abs(sx - 1.0) > 1e-4 or abs(sy - 1.0) > 1e-4:
        print(f"      Canvas Auto-Scaling: ({sx:.3f}x, {sy:.3f}y) -> target ({bg_w}x{bg_h})")
    for idx, ev in enumerate(plan.events, 1):
        print(f"      Event {idx} [{ev.id}]: type={ev.type}, t=[{ev.t_start:.2f}s -> {ev.t_end:.2f}s], bbox={ev.bbox}")

    # 4. Measure audio duration and compute video duration
    audio_dur = get_audio_duration(audio_path)
    video_dur = audio_dur + 1.0  # audio duration + 1 second
    total_frames = int(math.ceil(video_dur * fps))
    print(f"[3/5] Audio & Timing Analysis:")
    print(f"      Audio Duration: {audio_dur:.2f}s ({audio_path})")
    print(f"      Video Duration: {video_dur:.2f}s (Audio + 1.0s pad)")
    print(f"      Framerate:      {fps} FPS")
    print(f"      Total Frames:   {total_frames}")
    print(f"      Target Canvas:  {target_w} x {target_h} (Padded without distortion)")

    # 5. Build FFmpeg command with rawvideo stdin pipe and scale/pad filter
    vf_filter = (
        f"scale={target_w}:{target_h}:force_original_aspect_ratio=decrease:flags=lanczos,"
        f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2:color=white"
    )
    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{bg_w}x{bg_h}",
        "-pix_fmt", "rgb24",
        "-r", str(fps),
        "-i", "-",  # stdin pipe for raw frames
        "-i", audio_path,  # audio stream
        "-vf", vf_filter,
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "medium",
        "-crf", "18",
        "-c:a", "copy",
        "-t", f"{video_dur:.3f}",
        output_path,
    ]

    print(f"[4/5] Launching FFmpeg encoder process...")
    process = subprocess.Popen(
        ffmpeg_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    # 6. Render frames deterministically and stream to FFmpeg
    print(f"[5/5] Streaming frames to FFmpeg...")
    start_wall = time.time()
    last_report_pct = -1

    try:
        assert process.stdin is not None
        for i in range(total_frames):
            t = i / fps
            rendered_frame = frame(t, plan.events, background)
            process.stdin.write(rendered_frame.tobytes())

            # Progress reporting every 10%
            pct = int((i + 1) * 100 / total_frames)
            if pct % 10 == 0 and pct != last_report_pct:
                elapsed = time.time() - start_wall
                fps_render = (i + 1) / max(0.001, elapsed)
                print(f"      Progress: {pct:3d}% | Frame {i+1:4d}/{total_frames} | t={t:5.2f}s | {fps_render:5.1f} fps")
                last_report_pct = pct

        process.stdin.close()
    except BrokenPipeError:
        _, stderr_data = process.communicate()
        raise RuntimeError(f"FFmpeg stdin pipe broken prematurely:\n{stderr_data.decode('utf-8', errors='replace')}")

    stdout_data, stderr_data = process.communicate()
    if process.returncode != 0:
        raise RuntimeError(
            f"FFmpeg encoding failed (exit code {process.returncode}):\n{stderr_data.decode('utf-8', errors='replace')}"
        )

    render_elapsed = time.time() - start_wall
    out_size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print("=" * 60)
    print("✅ Rendering Complete!")
    print(f"   Output File:     {output_path}")
    print(f"   File Size:       {out_size_mb:.2f} MB")
    print(f"   Render Time:     {render_elapsed:.2f}s ({total_frames / render_elapsed:.1f} fps)")
    print("=" * 60)


def main(args: Optional[list] = None) -> int:
    """CLI entrypoint supporting run, render-only, and legacy render."""
    parser = argparse.ArgumentParser(
        prog="pw-annotator",
        description="PW-Annotator: Automated Educational Video Annotation System",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # --------------------------------------------------------------------------
    # Subcommand: run (Complete End-to-End Pipeline)
    # --------------------------------------------------------------------------
    run_parser = subparsers.add_parser("run", help="Run complete end-to-end annotation pipeline")
    run_parser.add_argument(
        "--image",
        default="inputs/background.png",
        help="Path to question background image (default: inputs/background.png)",
    )
    run_parser.add_argument(
        "--audio",
        default="inputs/audio.mpeg",
        help="Path to teacher audio file (default: inputs/audio.mpeg)",
    )
    run_parser.add_argument(
        "--out",
        default="output/final.mp4",
        help="Path to output MP4 video file (default: output/final.mp4)",
    )
    run_parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Target video framerate (default: 30)",
    )
    run_parser.add_argument(
        "--sync-offset",
        type=float,
        default=0.3,
        help="Audio-visual synchronization offset in seconds (default: 0.3)",
    )
    run_parser.add_argument(
        "--fallback",
        action="store_true",
        help="Use manual annotation fallback if Gemini API is unavailable or fails",
    )
    run_parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate all pipeline stages instead of reusing cached results",
    )
    run_parser.add_argument(
        "--model",
        default=None,
        help="Gemini model name override (default: gemini-2.5-flash)",
    )

    # --------------------------------------------------------------------------
    # Subcommand: render-only (Fast re-render from resolved annotations)
    # --------------------------------------------------------------------------
    render_only_parser = subparsers.add_parser(
        "render-only",
        help="Fast re-render directly from resolved annotations without re-running OCR or Gemini",
    )
    render_only_parser.add_argument(
        "--out",
        default="output/final.mp4",
        help="Path to output MP4 video file (default: output/final.mp4)",
    )
    render_only_parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Target video framerate (default: 30)",
    )
    render_only_parser.add_argument(
        "--events",
        default="build/annotations.resolved.json",
        help="Path to resolved annotations JSON (default: build/annotations.resolved.json)",
    )
    render_only_parser.add_argument(
        "--image",
        default="inputs/background.png",
        help="Path to background image (default: inputs/background.png)",
    )
    render_only_parser.add_argument(
        "--audio",
        default="inputs/audio.mpeg",
        help="Path to audio narration file (default: inputs/audio.mpeg)",
    )

    # --------------------------------------------------------------------------
    # Subcommand: render (Legacy / Direct)
    # --------------------------------------------------------------------------
    render_parser = subparsers.add_parser("render", help="Render video from annotations JSON (legacy)")
    render_parser.add_argument(
        "--events",
        required=True,
        help="Path to annotations.json containing event list",
    )
    render_parser.add_argument(
        "--out",
        required=True,
        help="Path to output MP4 video file",
    )
    render_parser.add_argument(
        "--background",
        default="inputs/background.png",
        help="Path to background image (default: inputs/background.png)",
    )
    render_parser.add_argument(
        "--audio",
        default="inputs/audio.mpeg",
        help="Path to audio narration file (default: inputs/audio.mpeg)",
    )
    render_parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Target video frames per second (default: 30)",
    )
    render_parser.add_argument(
        "--width",
        type=int,
        default=1920,
        help="Target canvas width (default: 1920)",
    )
    render_parser.add_argument(
        "--height",
        type=int,
        default=1080,
        help="Target canvas height (default: 1080)",
    )

    parsed = parser.parse_args(args)

    if parsed.command == "run":
        try:
            from src.pipeline import PipelineRunner
            runner = PipelineRunner(
                image_path=parsed.image,
                audio_path=parsed.audio,
                output_path=parsed.out,
                fps=parsed.fps,
                sync_offset=parsed.sync_offset,
                fallback=parsed.fallback,
                force=parsed.force,
                model_name=parsed.model,
            )
            runner.run()
            return 0
        except Exception as e:
            print(f"❌ Error during pipeline execution: {e}", file=sys.stderr)
            return 1

    elif parsed.command == "render-only":
        try:
            from src.pipeline import run_render_only
            run_render_only(
                resolved_path=parsed.events,
                output_path=parsed.out,
                image_path=parsed.image,
                audio_path=parsed.audio,
                fps=parsed.fps,
            )
            return 0
        except Exception as e:
            print(f"❌ Error during render-only: {e}", file=sys.stderr)
            return 1

    elif parsed.command == "render":
        try:
            render_video(
                events_path=parsed.events,
                output_path=parsed.out,
                background_path=parsed.background,
                audio_path=parsed.audio,
                fps=parsed.fps,
                target_w=parsed.width,
                target_h=parsed.height,
            )
            return 0
        except Exception as e:
            print(f"❌ Error during rendering: {e}", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
