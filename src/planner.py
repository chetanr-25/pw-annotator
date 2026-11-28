"""Annotation planner: LLM-powered annotation script generation and coordinate resolution."""

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Literal, Optional, Set, Tuple

import cv2
from dotenv import load_dotenv
from PIL import Image
from pydantic import BaseModel, Field, field_validator, model_validator

load_dotenv()

# System prompt exactly as specified
SYSTEM_PROMPT = """You are an expert teacher annotating a question live on a digital whiteboard while narrating the solution.

You receive:
1. The slide image.
2. OCR regions with IDs.
3. Free writing zones with IDs.
4. A word-level transcript with timestamps.

Produce an annotation script that mirrors what a good teacher would hand-draw.

Your responsibilities:
- Highlight key givens as they are mentioned.
- Write the formula and each solution step in free zones as they are spoken.
- Draw a small labeled diagram if geometry is involved.
- Circle or tick the final answer option when the teacher identifies it.

STRICT RULES:

1. Never output pixel coordinates.
2. Every event must reference either an existing OCR region ID or an available free-zone ID.
3. Use region IDs for annotations targeting existing slide content.
4. Use free-zone IDs for newly written text and drawings.
5. Written text must be short, with no more than 40 characters per line.
6. Use Unicode mathematical symbols where appropriate, such as √, ², ≤.
7. Never overlap earlier writing. Stack solution steps from top to bottom within the available writing zone.
8. Respect free-zone overlap and compatibility metadata. Do not place independent annotations in overlapping zones.
9. Each event must have a valid timestamp taken directly from the transcript.
10. The event must begin when the teacher says the relevant word or phrase. Do not invent timestamps.
11. Use the timestamp of the first relevant word as the event's start time.
12. Synchronize event durations to the teacher's spoken explanation:
    - Writing events: start when the teacher begins explaining the expression and end when the teacher finishes speaking that phrase/step, so progressive handwriting reveals naturally in pace with the teacher's voice.
    - Highlights: span the duration of reading the highlighted text.
    - Answer markings (tick, box, circle): begin only when the teacher explicitly announces the answer option, lasting approximately 1.0–2.0 seconds.
13. Do not create more than 12 events.
14. Follow the teacher's actual explanation. Do not invent additional mathematical steps or change the teacher's solution.
15. If the transcript is unclear or incomplete, do not fabricate missing explanations.
16. Return only valid JSON matching the required schema."""

ALLOWED_EVENT_TYPES = (
    "highlight",
    "underline",
    "circle",
    "box",
    "arrow",
    "write",
    "draw",
    "tick",
)

TARGET_BASED_TYPES = {"highlight", "underline", "circle", "box", "arrow", "tick"}
ZONE_BASED_TYPES = {"write", "draw"}


# ==============================================================================
# PYDANTIC SCHEMAS
# ==============================================================================

class DrawingPrimitive(BaseModel):
    """Drawing primitive using local [0, 100] coordinate system."""
    type: Literal["line", "circle", "label", "point", "axis", "polygon"]
    x1: Optional[float] = Field(None, ge=0.0, le=100.0)
    y1: Optional[float] = Field(None, ge=0.0, le=100.0)
    x2: Optional[float] = Field(None, ge=0.0, le=100.0)
    y2: Optional[float] = Field(None, ge=0.0, le=100.0)
    cx: Optional[float] = Field(None, ge=0.0, le=100.0)
    cy: Optional[float] = Field(None, ge=0.0, le=100.0)
    r: Optional[float] = Field(None, ge=0.0, le=100.0)
    x: Optional[float] = Field(None, ge=0.0, le=100.0)
    y: Optional[float] = Field(None, ge=0.0, le=100.0)
    text: Optional[str] = None
    points: Optional[List[List[float]]] = None
    labels: Optional[List[str]] = None

    @model_validator(mode="after")
    def validate_primitive(self) -> "DrawingPrimitive":
        t = self.type
        if t in ("line", "axis"):
            if any(v is None for v in [self.x1, self.y1, self.x2, self.y2]):
                raise ValueError(f"Primitive '{t}' requires x1, y1, x2, y2 in range [0, 100]")
        elif t == "circle":
            if any(v is None for v in [self.cx, self.cy, self.r]):
                raise ValueError("Primitive 'circle' requires cx, cy, r in range [0, 100]")
        elif t == "label":
            if self.x is None or self.y is None or not self.text:
                raise ValueError("Primitive 'label' requires x, y in range [0, 100] and non-empty text")
        elif t == "point":
            if self.x is None or self.y is None:
                raise ValueError("Primitive 'point' requires x, y in range [0, 100]")
        elif t == "polygon":
            if not self.points or len(self.points) < 3:
                raise ValueError("Primitive 'polygon' requires at least 3 points")
            for pt in self.points:
                if len(pt) != 2 or not (0.0 <= pt[0] <= 100.0 and 0.0 <= pt[1] <= 100.0):
                    raise ValueError(f"Polygon point {pt} must be [x, y] with coordinates in [0, 100]")
        return self


class AnnotationEvent(BaseModel):
    """Single timed annotation event."""
    id: str = Field(..., description="Unique event identifier")
    type: Literal[
        "highlight",
        "underline",
        "circle",
        "box",
        "arrow",
        "write",
        "draw",
        "tick",
    ]
    anchor_word_index: int = Field(..., ge=0, description="Index of triggering transcript word")
    t_start: float = Field(..., ge=0.0, description="Event start timestamp (seconds)")
    t_end: float = Field(..., ge=0.0, description="Event completion timestamp (seconds)")
    target: Optional[str] = Field(None, description="Existing OCR region ID for target-based events")
    zone: Optional[str] = Field(None, description="Free-zone ID for write/draw events")
    text: Optional[str] = Field(None, description="Text content for writing or labels (max 40 chars/line)")
    duration: Optional[float] = Field(None, ge=0.0, description="Optional duration in seconds")
    style: Dict[str, Any] = Field(default_factory=dict, description="Visual styling parameters")
    primitives: Optional[List[DrawingPrimitive]] = Field(None, description="Drawing primitives for draw events")
    local_position: Optional[List[float]] = Field(None, description="Local [x, y] in [0, 100] for write events")

    @model_validator(mode="before")
    @classmethod
    def normalize_aliases(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "target_id" in data and "target" not in data:
                data["target"] = data.pop("target_id")
            if "zone_id" in data and "zone" not in data:
                data["zone"] = data.pop("zone_id")
            if "location" in data and "local_position" not in data:
                data["local_position"] = data.pop("location")
        return data

    @field_validator("id")
    @classmethod
    def validate_id_non_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Event ID cannot be empty")
        return v.strip()

    @model_validator(mode="after")
    def validate_event_structure(self) -> "AnnotationEvent":
        if self.t_end <= self.t_start:
            raise ValueError(
                f"Event '{self.id}': t_end ({self.t_end}) must be strictly greater than t_start ({self.t_start})"
            )

        # Target-based vs Zone-based mutual exclusivity
        if self.type in TARGET_BASED_TYPES:
            if not self.target:
                raise ValueError(
                    f"Event '{self.id}' of type '{self.type}' requires 'target' region ID"
                )
            if self.zone is not None:
                raise ValueError(
                    f"Event '{self.id}' of type '{self.type}' must not specify 'zone'"
                )
        elif self.type in ZONE_BASED_TYPES:
            if not self.zone:
                raise ValueError(
                    f"Event '{self.id}' of type '{self.type}' requires 'zone' ID"
                )
            if self.target is not None:
                raise ValueError(
                    f"Event '{self.id}' of type '{self.type}' must not specify 'target'"
                )
            if self.type == "write" and (not self.text or not self.text.strip()):
                raise ValueError(
                    f"Event '{self.id}' of type 'write' requires non-empty 'text'"
                )
            if self.type == "draw" and (not self.primitives or len(self.primitives) == 0):
                raise ValueError(
                    f"Event '{self.id}' of type 'draw' requires at least one primitive in 'primitives'"
                )

        if self.local_position is not None:
            if len(self.local_position) != 2 or not (
                0.0 <= self.local_position[0] <= 100.0 and 0.0 <= self.local_position[1] <= 100.0
            ):
                raise ValueError(
                    f"Event '{self.id}': local_position must be [x, y] with coordinates in [0, 100]"
                )

        if self.duration is None:
            self.duration = round(self.t_end - self.t_start, 2)

        return self


class AnnotationPlan(BaseModel):
    """Complete collection of annotation events produced by LLM or manual fallback."""
    events: List[AnnotationEvent] = Field(
        ...,
        max_length=12,
        description="Chronologically planned annotation events (at most 12)",
    )

    @model_validator(mode="before")
    @classmethod
    def normalize_plan_input(cls, data: Any) -> Any:
        if isinstance(data, list):
            return {"events": data}
        return data

    @model_validator(mode="after")
    def validate_plan_constraints(self) -> "AnnotationPlan":
        if len(self.events) > 12:
            raise ValueError(f"Plan exceeds limit of 12 events: got {len(self.events)}")

        seen_ids: Set[str] = set()
        for evt in self.events:
            if evt.id in seen_ids:
                raise ValueError(f"Duplicate event ID detected: '{evt.id}'")
            seen_ids.add(evt.id)

        return self


# ==============================================================================
# CONTEXTUAL VALIDATION & COORDINATE RESOLUTION
# ==============================================================================

def validate_plan_against_context(
    plan: AnnotationPlan,
    transcript_words: List[Dict[str, Any]],
    region_ids: Set[str],
    free_zone_ids: Set[str],
) -> None:
    """Validate that event IDs, anchor indices, timestamps, and spatial references match context."""
    num_words = len(transcript_words)

    for evt in plan.events:
        # 1. Validate anchor word index
        if not (0 <= evt.anchor_word_index < num_words):
            raise ValueError(
                f"Event '{evt.id}': anchor_word_index {evt.anchor_word_index} is out of bounds (0..{num_words - 1})"
            )

        anchor_word = transcript_words[evt.anchor_word_index]
        expected_t = float(anchor_word["start"])

        # 2. Validate start timestamp matches anchor word
        if abs(evt.t_start - expected_t) > 0.05:
            raise ValueError(
                f"Event '{evt.id}': t_start ({evt.t_start}s) does not match anchor word "
                f"'{anchor_word['word']}' start timestamp ({expected_t}s)"
            )

        # 3. Validate target region reference
        if evt.target and evt.target not in region_ids:
            raise ValueError(
                f"Event '{evt.id}': referenced target region ID '{evt.target}' does not exist in regions.json"
            )

        # 4. Validate free-zone reference
        if evt.zone and evt.zone not in free_zone_ids:
            raise ValueError(
                f"Event '{evt.id}': referenced free-zone ID '{evt.zone}' does not exist in free_zones.json"
            )


def resolve_coordinates(
    plan: AnnotationPlan,
    regions_by_id: Dict[str, Dict[str, Any]],
    free_zones_by_id: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Resolve target regions and local [0, 100] zone coordinates into slide pixel space."""
    resolved_events = []

    for evt in plan.events:
        evt_dict = evt.model_dump()

        if evt.type in TARGET_BASED_TYPES:
            if not evt.target or evt.target not in regions_by_id:
                raise KeyError(f"Cannot resolve unknown target region ID: '{evt.target}'")
            target_region = regions_by_id[evt.target]
            evt_dict["resolved_bbox"] = [float(v) for v in target_region["bbox"]]

        elif evt.type in ZONE_BASED_TYPES:
            if not evt.zone or evt.zone not in free_zones_by_id:
                raise KeyError(f"Cannot resolve unknown free-zone ID: '{evt.zone}'")

            zone_entry = free_zones_by_id[evt.zone]
            zx1, zy1, zx2, zy2 = [float(v) for v in zone_entry["bbox"]]
            zw = zx2 - zx1
            zh = zy2 - zy1

            evt_dict["resolved_zone_bbox"] = [zx1, zy1, zx2, zy2]

            # Resolve drawing primitives
            if evt.type == "draw" and evt.primitives:
                resolved_prims = []
                all_xs: List[float] = []
                all_ys: List[float] = []

                for prim in evt.primitives:
                    p_dict = prim.model_dump(exclude_none=True)

                    if prim.type in ("line", "axis"):
                        rx1 = round(zx1 + (prim.x1 / 100.0) * zw, 1)
                        ry1 = round(zy1 + (prim.y1 / 100.0) * zh, 1)
                        rx2 = round(zx1 + (prim.x2 / 100.0) * zw, 1)
                        ry2 = round(zy1 + (prim.y2 / 100.0) * zh, 1)
                        p_dict.update({"x1": rx1, "y1": ry1, "x2": rx2, "y2": ry2})
                        all_xs.extend([rx1, rx2])
                        all_ys.extend([ry1, ry2])

                    elif prim.type == "circle":
                        rcx = round(zx1 + (prim.cx / 100.0) * zw, 1)
                        rcy = round(zy1 + (prim.cy / 100.0) * zh, 1)
                        rr = round(min(zw, zh) * (prim.r / 100.0), 1)
                        p_dict.update({"cx": rcx, "cy": rcy, "r": rr})
                        all_xs.extend([rcx - rr, rcx + rr])
                        all_ys.extend([rcy - rr, rcy + rr])

                    elif prim.type in ("label", "point"):
                        rx = round(zx1 + (prim.x / 100.0) * zw, 1)
                        ry = round(zy1 + (prim.y / 100.0) * zh, 1)
                        p_dict.update({"x": rx, "y": ry})
                        all_xs.append(rx)
                        all_ys.append(ry)

                    elif prim.type == "polygon" and prim.points:
                        resolved_pts = []
                        for pt in prim.points:
                            px = round(zx1 + (pt[0] / 100.0) * zw, 1)
                            py = round(zy1 + (pt[1] / 100.0) * zh, 1)
                            resolved_pts.append([px, py])
                            all_xs.append(px)
                            all_ys.append(py)
                        p_dict["points"] = resolved_pts

                    resolved_prims.append(p_dict)

                evt_dict["resolved_primitives"] = resolved_prims
                if all_xs and all_ys:
                    evt_dict["resolved_bbox"] = [
                        max(zx1, min(all_xs)),
                        max(zy1, min(all_ys)),
                        min(zx2, max(all_xs)),
                        min(zy2, max(all_ys)),
                    ]
                else:
                    evt_dict["resolved_bbox"] = [zx1, zy1, zx2, zy2]

            # Resolve write position
            elif evt.type == "write":
                if evt.local_position:
                    lx, ly = evt.local_position
                    px = round(zx1 + (lx / 100.0) * zw, 1)
                    py = round(zy1 + (ly / 100.0) * zh, 1)
                    text_len = len(evt.text or "")
                    evt_dict["resolved_position"] = [px, py]
                    evt_dict["resolved_bbox"] = [
                        px,
                        py,
                        min(zx2, round(px + text_len * 12.0, 1)),
                        min(zy2, round(py + 28.0, 1)),
                    ]
                else:
                    evt_dict["resolved_bbox"] = [zx1, zy1, zx2, zy2]

        resolved_events.append(evt_dict)

    return resolved_events


# ==============================================================================
# LLM INTERACTION WITH RETRY
# ==============================================================================

def plan_annotations_with_gemini(
    image_path: str,
    regions: List[Dict[str, Any]],
    free_zones: List[Dict[str, Any]],
    transcript_data: Dict[str, Any],
    model_name: Optional[str] = None,
    max_retries: int = 3,
) -> AnnotationPlan:
    """Generate annotation plan using Google Gemini Multimodal API with retry on validation failure."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Gemini API key not found. Please set GEMINI_API_KEY or GOOGLE_API_KEY in your environment, "
            "or use the manual fallback mode with '--fallback'."
        )

    try:
        from google import genai
        from google.genai import types
    except ImportError as e:
        raise ImportError(
            "google-genai SDK is not installed. Please install google-genai or use '--fallback'."
        ) from e

    model_name = model_name or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    client = genai.Client(api_key=api_key)

    pil_img = Image.open(image_path)
    transcript_words = transcript_data.get("words", [])

    # Prepare structured context for the model
    context_prompt = {
        "task": "Generate annotation script for live teacher whiteboard solution",
        "ocr_regions": [
            {
                "id": r["id"],
                "level": r.get("level"),
                "text": r.get("text"),
                "bbox": r.get("bbox"),
                "parent_id": r.get("parent_id"),
            }
            for r in regions
        ],
        "available_free_zones": [
            {
                "id": z["id"],
                "hint": z.get("hint"),
                "area": z.get("area"),
                "bbox": z.get("bbox"),
                "compatible_with": z.get("compatible_with", []),
                "usage_rule": z.get("usage_rule", ""),
            }
            for z in free_zones
        ],
        "transcript_words": [
            {"index": i, "word": w["word"], "start": w["start"], "end": w["end"]}
            for i, w in enumerate(transcript_words)
        ],
        "instructions": (
            "Select anchor_word_index from transcript_words. Match t_start exactly to that word's start timestamp. "
            "Use target region ID for highlights/ticks. Use zone ID and [0, 100] local coordinates for write/draw. "
            "Return valid JSON matching the schema: {\"events\": [...]}. Maximum 12 events."
        ),
        "schema_example": {
            "events": [
                {
                    "id": "evt_1",
                    "type": "highlight",
                    "anchor_word_index": 13,
                    "t_start": 5.43,
                    "t_end": 6.8,
                    "target": "r1_t7",
                },
                {
                    "id": "evt_2",
                    "type": "write",
                    "anchor_word_index": 41,
                    "t_start": 17.07,
                    "t_end": 22.5,
                    "zone": "free_1",
                    "text": "d = √[(x₂ - x₁)² + (y₂ - y₁)²]",
                    "local_position": [5.0, 10.0],
                },
            ]
        },
    }

    region_ids = {r["id"] for r in regions}
    free_zone_ids = {z["id"] for z in free_zones}

    messages = [
        pil_img,
        json.dumps(context_prompt, indent=2),
    ]

    last_error: Optional[Exception] = None

    for attempt in range(1, max_retries + 1):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=messages,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    temperature=0.2,
                ),
            )

            raw_text = response.text.strip()
            # Clean possible markdown wrapping if returned
            if raw_text.startswith("```json"):
                raw_text = raw_text[7:]
            if raw_text.startswith("```"):
                raw_text = raw_text[3:]
            if raw_text.endswith("```"):
                raw_text = raw_text[:-3]
            raw_text = raw_text.strip()

            parsed_json = json.loads(raw_text)
            plan = AnnotationPlan.model_validate(parsed_json)
            validate_plan_against_context(plan, transcript_words, region_ids, free_zone_ids)

            return plan

        except Exception as e:
            last_error = e
            if attempt < max_retries:
                error_feedback = (
                    f"Attempt {attempt} failed validation with error: {str(e)}\n"
                    "Please correct the JSON output strictly according to the schema and instructions. "
                    "Ensure all anchor_word_index, timestamps, targets, and zones match the input exactly. "
                    "Return ONLY the corrected JSON."
                )
                messages.append(error_feedback)

    raise RuntimeError(
        f"Failed to generate valid annotation plan after {max_retries} attempts. Last error: {last_error}"
    )


# ==============================================================================
# PIPELINE EXECUTION & CLI
# ==============================================================================

def load_json_file(path: str, description: str) -> Any:
    """Load and validate JSON file existence and readability."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{description} file not found: {path}")
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"Malformed JSON in {description} ({path}): {e}") from e


def run_planner(
    background_path: str = "inputs/background.png",
    regions_path: str = "build/regions.json",
    free_zones_path: str = "build/free_zones.json",
    transcript_path: str = "build/transcript.json",
    manual_fallback_path: str = "build/annotations.manual.json",
    output_path: str = "build/annotations.json",
    fallback: bool = False,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute complete annotation planning pipeline."""
    # 1. Verify and read input files
    if not os.path.isfile(background_path):
        raise FileNotFoundError(f"Background image not found: {background_path}")

    img = cv2.imread(background_path)
    if img is None:
        raise ValueError(f"Failed to read image at: {background_path}")
    img_h, img_w, _ = img.shape

    regions = load_json_file(regions_path, "Regions")
    free_zones = load_json_file(free_zones_path, "Free Zones")
    transcript = load_json_file(transcript_path, "Transcript")

    regions_by_id = {r["id"]: r for r in regions}
    free_zones_by_id = {z["id"]: z for z in free_zones}
    transcript_words = transcript.get("words", [])

    region_ids = set(regions_by_id.keys())
    free_zone_ids = set(free_zones_by_id.keys())

    # 2. Planning step (LLM vs Manual Fallback)
    planning_mode = "manual_fallback" if fallback else "gemini"

    if fallback:
        manual_data = load_json_file(manual_fallback_path, "Manual Fallback Annotations")
        plan = AnnotationPlan.model_validate(manual_data)
        validate_plan_against_context(plan, transcript_words, region_ids, free_zone_ids)
    else:
        plan = plan_annotations_with_gemini(
            image_path=background_path,
            regions=regions,
            free_zones=free_zones,
            transcript_data=transcript,
            model_name=model_name,
        )

    # 3. Coordinate resolution
    resolved_events = resolve_coordinates(plan, regions_by_id, free_zones_by_id)

    referenced_regions = sorted(list({e["target"] for e in resolved_events if e.get("target")}))
    referenced_zones = sorted(list({e["zone"] for e in resolved_events if e.get("zone")}))

    output_data = {
        "planning_mode": planning_mode,
        "image_dimensions": {
            "width": img_w,
            "height": img_h,
        },
        "transcript_metadata": {
            "duration": transcript.get("duration", 0.0),
            "word_count": len(transcript_words),
            "language": transcript.get("language", "en"),
        },
        "referenced_regions": referenced_regions,
        "referenced_zones": referenced_zones,
        "events": resolved_events,
    }

    # 4. Save annotations.json
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    return output_data


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point for planner."""
    parser = argparse.ArgumentParser(
        prog="pw-annotator.planner",
        description="Generate synchronized annotation plan from slide, transcript, and OCR regions.",
    )
    parser.add_argument(
        "--fallback",
        action="store_true",
        help="Use manual fallback annotations (build/annotations.manual.json) without calling Gemini API",
    )
    parser.add_argument(
        "--background",
        default="inputs/background.png",
        help="Path to background slide image (default: inputs/background.png)",
    )
    parser.add_argument(
        "--regions",
        default="build/regions.json",
        help="Path to regions JSON (default: build/regions.json)",
    )
    parser.add_argument(
        "--free-zones",
        default="build/free_zones.json",
        help="Path to free zones JSON (default: build/free_zones.json)",
    )
    parser.add_argument(
        "--transcript",
        default="build/transcript.json",
        help="Path to transcript JSON (default: build/transcript.json)",
    )
    parser.add_argument(
        "--manual",
        default="build/annotations.manual.json",
        help="Path to manual fallback JSON (default: build/annotations.manual.json)",
    )
    parser.add_argument(
        "--output",
        default="build/annotations.json",
        help="Output annotations JSON path (default: build/annotations.json)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Gemini model name (default: from GEMINI_MODEL env or gemini-2.5-flash)",
    )

    args = parser.parse_args(argv)

    try:
        result = run_planner(
            background_path=args.background,
            regions_path=args.regions,
            free_zones_path=args.free_zones,
            transcript_path=args.transcript,
            manual_fallback_path=args.manual,
            output_path=args.output,
            fallback=args.fallback,
            model_name=args.model,
        )

        mode_name = "MANUAL FALLBACK (Offline)" if result["planning_mode"] == "manual_fallback" else "GEMINI MULTIMODAL"
        print("=" * 72)
        print("PW-Annotator: Phase 4 Annotation Planning Complete")
        print("=" * 72)
        print(f"Planning Mode:       {mode_name}")
        print(f"Total Events:        {len(result['events'])}")
        print(f"Referenced Regions:  {', '.join(result['referenced_regions']) or 'None'}")
        print(f"Referenced Zones:    {', '.join(result['referenced_zones']) or 'None'}")
        print("-" * 72)
        print(f"{'ID':<8} {'Type':<12} {'Target/Zone':<14} {'t_start':<8} {'t_end':<8} {'Description'}")
        print("-" * 72)
        for evt in result["events"]:
            tz = evt.get("target") or evt.get("zone") or "-"
            desc = evt.get("text") or (f"{len(evt.get('primitives', []))} primitives" if evt.get("primitives") else "-")
            if len(desc) > 28:
                desc = desc[:25] + "..."
            print(f"{evt['id']:<8} {evt['type']:<12} {tz:<14} {evt['t_start']:<8.2f} {evt['t_end']:<8.2f} {desc}")
        print("=" * 72)
        print(f"Output saved to:     {args.output}")

        return 0

    except Exception as e:
        print(f"❌ Planning error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
