"""Command-line interface for PW-Annotator."""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from typing import Optional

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
    plan = AnnotationPlan.from_data(raw_data)
    print(f"[2/5] Loaded and validated {len(plan.events)} event(s) from {events_path}")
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
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(
        prog="pw-annotator",
        description="PW-Annotator: Automated Educational Video Annotation System",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Subcommand: render
    render_parser = subparsers.add_parser("render", help="Render video from annotations JSON")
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

    if parsed.command == "render":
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
