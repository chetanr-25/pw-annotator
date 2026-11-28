"""Pipeline orchestration and intelligent caching for PW-Annotator."""

import hashlib
import json
import os
import shutil
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.analyze_image import analyze_image
from src.cli import render_video
from src.planner import run_planner
from src.schema import AnnotationPlan
from src.transcribe import transcribe_audio
from src.validate import resolve_and_validate

CACHE_MANIFEST_PATH = "build/cache_manifest.json"


def compute_sha256(file_path: str) -> str:
    """Compute SHA-256 hash of a file."""
    if not os.path.isfile(file_path):
        return ""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            if isinstance(chunk, str):
                chunk = chunk.encode("utf-8")
            hasher.update(chunk)
    return hasher.hexdigest()


def load_manifest(manifest_path: str = CACHE_MANIFEST_PATH) -> Dict[str, Any]:
    """Load existing cache manifest or return a fresh skeleton."""
    if os.path.isfile(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "inputs": {},
        "config": {},
        "stages": {},
    }


def save_manifest(manifest: Dict[str, Any], manifest_path: str = CACHE_MANIFEST_PATH) -> None:
    """Save updated cache manifest."""
    os.makedirs(os.path.dirname(os.path.abspath(manifest_path)), exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


# ==============================================================================
# CONTENT VALIDATORS (Never trust a file just because it exists)
# ==============================================================================

def validate_transcript_cache(path: str) -> bool:
    """Check that transcript JSON exists, is valid, and contains words & segments."""
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return False
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return (
            isinstance(data, dict)
            and "words" in data
            and isinstance(data["words"], list)
            and len(data["words"]) > 0
            and "segments" in data
        )
    except Exception:
        return False


def validate_image_analysis_cache(regions_path: str, free_zones_path: str) -> bool:
    """Check that regions and free_zones exist and are valid lists/dicts."""
    for p in [regions_path, free_zones_path]:
        if not os.path.isfile(p) or os.path.getsize(p) == 0:
            return False
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, (list, dict)) or len(data) == 0:
                return False
        except Exception:
            return False
    return True


def validate_planner_cache(path: str) -> bool:
    """Check that planner annotations JSON exists and has valid events."""
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return False
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        events = data.get("events", [])
        return isinstance(events, list) and len(events) > 0
    except Exception:
        return False


def validate_resolved_cache(path: str) -> bool:
    """Check that resolved annotations JSON passes Pydantic schema validation."""
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return False
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        plan = AnnotationPlan.from_data(data)
        return len(plan.events) > 0
    except Exception:
        return False


def validate_video_cache(path: str) -> bool:
    """Check that output video exists and has non-zero size."""
    return os.path.isfile(path) and os.path.getsize(path) > 1024


# ==============================================================================
# PIPELINE RUNNER
# ==============================================================================

class PipelineRunner:
    """Executes the full PW-Annotator pipeline with intelligent stage caching."""

    def __init__(
        self,
        image_path: str = "inputs/background.png",
        audio_path: str = "inputs/audio.mpeg",
        output_path: str = "output/final.mp4",
        fps: int = 30,
        sync_offset: float = 0.3,
        fallback: bool = False,
        force: bool = False,
        model_name: Optional[str] = None,
        progress_callback: Optional[Callable[[int, str, str, str], None]] = None,
    ):
        self.image_path = image_path
        self.audio_path = audio_path
        self.output_path = output_path
        self.fps = fps
        self.sync_offset = sync_offset
        self.fallback = fallback
        self.force = force
        self.model_name = model_name or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        self.progress_callback = progress_callback

        # Intermediate artifacts
        self.transcript_path = "build/transcript.json"
        self.regions_path = "build/regions.json"
        self.free_zones_path = "build/free_zones.json"
        self.overlay_path = "build/debug_overlay.png"
        self.image_analysis_path = "build/image_analysis.json"
        self.annotations_gemini_path = "build/annotations.gemini.json"
        self.annotations_fallback_path = "build/annotations.manual.json"
        self.annotations_path = "build/annotations.json"
        self.resolved_path = "build/annotations.resolved.json"

    def _notify(self, stage_idx: int, stage_name: str, message: str, status: str = "running") -> None:
        if self.progress_callback:
            self.progress_callback(stage_idx, stage_name, message, status)
        else:
            status_icon = "⏳" if status == "running" else ("✅" if status == "completed" else ("⚡" if status == "cached" else "❌"))
            print(f"[{status_icon} Stage {stage_idx}/5] {stage_name}: {message}")

    def run(self) -> Dict[str, Any]:
        """Execute all 5 stages in order, skipping cached stages when valid."""
        # 0. Validate required primary input files
        if not os.path.isfile(self.image_path):
            raise FileNotFoundError(f"Input image not found: {self.image_path}")
        if not os.path.isfile(self.audio_path):
            raise FileNotFoundError(f"Input audio not found: {self.audio_path}")

        image_hash = compute_sha256(self.image_path)
        audio_hash = compute_sha256(self.audio_path)

        manifest = load_manifest()
        cached_inputs = manifest.get("inputs", {})
        cached_config = manifest.get("config", {})
        cached_stages = manifest.get("stages", {})

        # Measure image dimensions dynamically
        img_w, img_h = 1024, 570
        if os.path.isfile(self.image_path):
            try:
                im = cv2.imread(self.image_path)
                if im is not None:
                    img_h, img_w = im.shape[:2]
            except Exception:
                pass

        # Invalidation detection
        image_changed = (cached_inputs.get("image_sha256") != image_hash)
        audio_changed = (cached_inputs.get("audio_sha256") != audio_hash)
        model_changed = (cached_config.get("model_name") != self.model_name)
        fallback_changed = (cached_config.get("fallback") != self.fallback)
        sync_offset_changed = (cached_config.get("sync_offset") != self.sync_offset)
        fps_changed = (cached_config.get("fps") != self.fps)

        # Check if resolved annotations were manually edited by the user
        resolved_manually_edited = False
        if os.path.isfile(self.resolved_path) and not self.force:
            current_resolved_hash = compute_sha256(self.resolved_path)
            last_recorded_resolved_hash = cached_stages.get("validate", {}).get("output_sha256")
            if last_recorded_resolved_hash and current_resolved_hash != last_recorded_resolved_hash:
                resolved_manually_edited = True

        stage_results: Dict[str, str] = {}

        # ----------------------------------------------------------------------
        # STAGE 1: Audio Transcription
        # ----------------------------------------------------------------------
        stage1_valid = (
            not self.force
            and not audio_changed
            and validate_transcript_cache(self.transcript_path)
            and cached_stages.get("transcribe", {}).get("output_sha256") == compute_sha256(self.transcript_path)
        )

        if stage1_valid:
            self._notify(1, "Audio Transcription", "Using cached transcription", "cached")
            stage_results["transcribe"] = "cached"
        else:
            self._notify(1, "Audio Transcription", "Transcribing audio narration with Faster-Whisper...", "running")
            transcribe_audio(
                input_path=self.audio_path,
                output_json_path=self.transcript_path,
            )
            stage_results["transcribe"] = "generated"
            self._notify(1, "Audio Transcription", "Transcription complete", "completed")

        transcript_hash = compute_sha256(self.transcript_path)

        # ----------------------------------------------------------------------
        # STAGE 2: Image Analysis & OCR
        # ----------------------------------------------------------------------
        stage2_valid = (
            not self.force
            and not image_changed
            and validate_image_analysis_cache(self.regions_path, self.free_zones_path)
            and cached_stages.get("analyze_image", {}).get("regions_sha256") == compute_sha256(self.regions_path)
        )

        if stage2_valid:
            self._notify(2, "Image Analysis", "Using cached OCR regions and free zones", "cached")
            stage_results["analyze_image"] = "cached"
        else:
            self._notify(2, "Image Analysis", "Running OCR & free-zone detection on question slide...", "running")
            line_regs, token_regs, free_z = analyze_image(
                image_path=self.image_path,
                regions_output_path=self.regions_path,
                free_zones_output_path=self.free_zones_path,
                overlay_output_path=self.overlay_path,
            )
            # Write image_analysis.json metadata artifact
            analysis_meta = {
                "image_path": self.image_path,
                "image_sha256": image_hash,
                "regions_path": self.regions_path,
                "free_zones_path": self.free_zones_path,
                "overlay_path": self.overlay_path,
                "line_region_count": len(line_regs),
                "token_region_count": len(token_regs),
                "free_zone_count": len(free_z),
            }
            with open(self.image_analysis_path, "w", encoding="utf-8") as f:
                json.dump(analysis_meta, f, indent=2)

            stage_results["analyze_image"] = "generated"
            self._notify(2, "Image Analysis", f"Analysis complete ({len(line_regs)} lines, {len(free_z)} zones)", "completed")

        regions_hash = compute_sha256(self.regions_path)
        free_zones_hash = compute_sha256(self.free_zones_path)

        # ----------------------------------------------------------------------
        # STAGE 3: AI Annotation Planning
        # ----------------------------------------------------------------------
        # Choose planning output path
        planner_target_path = self.annotations_gemini_path if not self.fallback else self.annotations_path

        stage3_valid = (
            not self.force
            and not image_changed
            and not audio_changed
            and not model_changed
            and not fallback_changed
            and validate_planner_cache(planner_target_path)
            and cached_stages.get("planner", {}).get("output_sha256") == compute_sha256(planner_target_path)
        )

        if stage3_valid:
            self._notify(3, "Annotation Planning", "Using cached annotation plan", "cached")
            stage_results["planner"] = "cached"
        else:
            mode_desc = "Manual Fallback" if self.fallback else f"Gemini API ({self.model_name})"
            self._notify(3, "Annotation Planning", f"Synthesizing annotation plan via {mode_desc}...", "running")
            try:
                run_planner(
                    background_path=self.image_path,
                    regions_path=self.regions_path,
                    free_zones_path=self.free_zones_path,
                    transcript_path=self.transcript_path,
                    manual_fallback_path=self.annotations_fallback_path,
                    output_path=planner_target_path,
                    fallback=self.fallback,
                    model_name=self.model_name,
                )
                stage_results["planner"] = "generated"
                self._notify(3, "Annotation Planning", "Planning complete", "completed")
            except Exception as e:
                if not self.fallback:
                    self._notify(3, "Annotation Planning", f"Gemini planning failed ({e}). Switching to manual fallback...", "running")
                    run_planner(
                        background_path=self.image_path,
                        regions_path=self.regions_path,
                        free_zones_path=self.free_zones_path,
                        transcript_path=self.transcript_path,
                        manual_fallback_path=self.annotations_fallback_path,
                        output_path=self.annotations_path,
                        fallback=True,
                    )
                    planner_target_path = self.annotations_path
                    stage_results["planner"] = "generated_fallback"
                    self._notify(3, "Annotation Planning", "Planning complete (via Fallback)", "completed")
                else:
                    raise

        planner_output_hash = compute_sha256(planner_target_path)

        # ----------------------------------------------------------------------
        # STAGE 4: Annotation Validation & Layout
        # ----------------------------------------------------------------------
        if resolved_manually_edited:
            self._notify(4, "Validation & Layout", "Preserving manually edited resolved annotations", "cached")
            stage_results["validate"] = "manual_preserved"
            # Validate manually edited file to ensure schema correctness
            with open(self.resolved_path, "r", encoding="utf-8") as f:
                edited_raw = json.load(f)
            AnnotationPlan.from_data(edited_raw)
        else:
            stage4_valid = (
                not self.force
                and not image_changed
                and not audio_changed
                and not model_changed
                and not fallback_changed
                and not sync_offset_changed
                and stage_results["planner"] == "cached"
                and validate_resolved_cache(self.resolved_path)
                and cached_stages.get("validate", {}).get("output_sha256") == compute_sha256(self.resolved_path)
            )

            if stage4_valid:
                self._notify(4, "Validation & Layout", "Using cached resolved layout", "cached")
                stage_results["validate"] = "cached"
            else:
                self._notify(4, "Validation & Layout", f"Resolving layout & timing (sync_offset={self.sync_offset}s)...", "running")
                with open(planner_target_path, "r", encoding="utf-8") as f:
                    plan_data = json.load(f)
                with open(self.regions_path, "r", encoding="utf-8") as f:
                    regs_data = json.load(f)
                with open(self.free_zones_path, "r", encoding="utf-8") as f:
                    zones_data = json.load(f)
                with open(self.transcript_path, "r", encoding="utf-8") as f:
                    trans_data = json.load(f)

                resolved_dict = resolve_and_validate(
                    events=plan_data,
                    regions=regs_data,
                    zones=zones_data,
                    transcript=trans_data,
                    image_shape=(img_w, img_h),
                    sync_offset=self.sync_offset,
                )

                os.makedirs(os.path.dirname(os.path.abspath(self.resolved_path)), exist_ok=True)
                with open(self.resolved_path, "w", encoding="utf-8") as f:
                    json.dump(resolved_dict, f, indent=2, ensure_ascii=False)

                stage_results["validate"] = "generated"
                self._notify(4, "Validation & Layout", f"Validation complete ({resolved_dict.get('validated_event_count', 0)} events)", "completed")

        resolved_hash = compute_sha256(self.resolved_path)

        # ----------------------------------------------------------------------
        # STAGE 5: Video Rendering
        # ----------------------------------------------------------------------
        stage5_valid = (
            not self.force
            and not image_changed
            and not audio_changed
            and not fps_changed
            and stage_results["validate"] == "cached"
            and validate_video_cache(self.output_path)
            and cached_stages.get("render", {}).get("output_sha256") == compute_sha256(self.output_path)
        )

        if stage5_valid:
            self._notify(5, "Video Rendering", f"Using existing rendered video: {self.output_path}", "cached")
            stage_results["render"] = "cached"
        else:
            self._notify(5, "Video Rendering", f"Rendering frames at {self.fps} FPS & muxing audio...", "running")
            render_video(
                events_path=self.resolved_path,
                output_path=self.output_path,
                background_path=self.image_path,
                audio_path=self.audio_path,
                fps=self.fps,
            )
            stage_results["render"] = "generated"
            self._notify(5, "Video Rendering", f"Rendering complete: {self.output_path}", "completed")

        video_hash = compute_sha256(self.output_path)

        # ----------------------------------------------------------------------
        # Update Cache Manifest
        # ----------------------------------------------------------------------
        updated_manifest = {
            "inputs": {
                "image_path": self.image_path,
                "image_sha256": image_hash,
                "image_dimensions": [img_w, img_h],
                "audio_path": self.audio_path,
                "audio_sha256": audio_hash,
            },
            "config": {
                "model_name": self.model_name,
                "fallback": self.fallback,
                "sync_offset": self.sync_offset,
                "fps": self.fps,
            },
            "stages": {
                "transcribe": {
                    "status": stage_results["transcribe"],
                    "output_path": self.transcript_path,
                    "output_sha256": transcript_hash,
                },
                "analyze_image": {
                    "status": stage_results["analyze_image"],
                    "regions_path": self.regions_path,
                    "regions_sha256": regions_hash,
                    "free_zones_path": self.free_zones_path,
                    "free_zones_sha256": free_zones_hash,
                },
                "planner": {
                    "status": stage_results["planner"],
                    "output_path": planner_target_path,
                    "output_sha256": planner_output_hash,
                },
                "validate": {
                    "status": stage_results["validate"],
                    "output_path": self.resolved_path,
                    "output_sha256": resolved_hash,
                },
                "render": {
                    "status": stage_results["render"],
                    "output_path": self.output_path,
                    "output_sha256": video_hash,
                },
            },
        }
        save_manifest(updated_manifest)

        return {
            "status": "success",
            "output_video": self.output_path,
            "stages": stage_results,
            "manifest": updated_manifest,
        }


def run_render_only(
    resolved_path: str = "build/annotations.resolved.json",
    output_path: str = "output/final.mp4",
    image_path: str = "inputs/background.png",
    audio_path: str = "inputs/audio.mpeg",
    fps: int = 30,
) -> Dict[str, Any]:
    """Execute render-only workflow: validate resolved annotations and render directly."""
    if not os.path.isfile(resolved_path):
        raise FileNotFoundError(f"Resolved annotations file not found: {resolved_path}")
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Background image not found: {image_path}")
    if not os.path.isfile(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    # Validate syntax and schema
    try:
        with open(resolved_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON syntax in {resolved_path}: {e}") from e

    # Validate Pydantic schema
    plan = AnnotationPlan.from_data(raw_data)
    if len(plan.events) == 0:
        raise ValueError(f"Resolved annotations contains 0 events in {resolved_path}")

    # Ensure events are sorted or valid
    for ev in plan.events:
        if ev.t_start > ev.t_end:
            raise ValueError(f"Event [{ev.id}] has t_start ({ev.t_start}) > t_end ({ev.t_end})")

    # Render video directly without touching intermediate analysis
    render_video(
        events_path=resolved_path,
        output_path=output_path,
        background_path=image_path,
        audio_path=audio_path,
        fps=fps,
    )

    # Update render entry in manifest if manifest exists
    manifest = load_manifest()
    if "stages" in manifest:
        manifest["stages"]["render"] = {
            "status": "render_only_generated",
            "output_path": output_path,
            "output_sha256": compute_sha256(output_path),
        }
        save_manifest(manifest)

    return {
        "status": "success",
        "output_video": output_path,
        "event_count": len(plan.events),
        "fps": fps,
    }
