"""Annotation validation, spatial layout, and timing synchronization engine."""

import argparse
import copy
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import cv2
from pydantic import BaseModel, Field

from src.planner import (
    TARGET_BASED_TYPES,
    ZONE_BASED_TYPES,
    AnnotationEvent,
    AnnotationPlan,
    load_json_file,
)

DEFAULT_SYNC_OFFSET = 0.3
DEFAULT_MIN_EVENT_DURATION = 0.5
DEFAULT_MIN_WRITE_GAP = 0.15
DEFAULT_LINE_HEIGHT_MULTIPLIER = 1.3
DEFAULT_MAX_FONT_SIZE = 26.0
DEFAULT_MIN_FONT_SIZE = 14.0


# ==============================================================================
# TEXT WRAPPING AND LAYOUT ENGINE
# ==============================================================================

def wrap_text_to_width(text: str, max_width: float, char_width: float) -> List[str]:
    """Greedily wrap text into lines that fit within max_width based on estimated char width."""
    if max_width <= 0.0 or char_width <= 0.0:
        return [line.strip() for line in text.split("\n") if line.strip()]

    paragraphs = text.strip().split("\n")
    all_lines: List[str] = []

    for para in paragraphs:
        words = para.strip().split(" ")
        curr_line: List[str] = []
        curr_len: float = 0.0

        for w in words:
            if not w:
                continue
            w_len = len(w) * char_width
            space_len = char_width if curr_line else 0.0

            if curr_line and (curr_len + space_len + w_len > max_width):
                all_lines.append(" ".join(curr_line))
                curr_line = [w]
                curr_len = w_len
            else:
                curr_line.append(w)
                curr_len += space_len + w_len

        if curr_line:
            all_lines.append(" ".join(curr_line))

    return all_lines if all_lines else [text]


def compute_text_layout(
    text: str,
    avail_w: float,
    avail_h: float,
    preferred_font_size: float = DEFAULT_MAX_FONT_SIZE,
    min_font_size: float = DEFAULT_MIN_FONT_SIZE,
    line_height_mult: float = DEFAULT_LINE_HEIGHT_MULTIPLIER,
) -> Tuple[List[str], float, float, float, float]:
    """Calculate the best fitting font size and line layout within available dimensions.

    Returns:
        (wrapped_lines, chosen_font_size, line_height, block_width, block_height)
    Raises:
        ValueError if the text cannot fit even at min_font_size.
    """
    if avail_w <= 0.0 or avail_h <= 0.0:
        raise ValueError(
            f"Text '{text}' cannot fit in allocated space (avail_w={avail_w:.1f}px, avail_h={avail_h:.1f}px). "
            f"Available dimensions must be strictly positive."
        )

    curr_size = float(preferred_font_size)

    while curr_size >= min_font_size:
        char_w = curr_size * 0.56
        line_h = curr_size * line_height_mult
        lines = wrap_text_to_width(text, avail_w, char_w)
        block_h = len(lines) * line_h
        block_w = max(len(l) * char_w for l in lines) if lines else 0.0

        if block_h <= avail_h and block_w <= avail_w:
            return lines, curr_size, line_h, block_w, block_h

        curr_size -= 1.0

    # If we reached here, even min_font_size does not fit
    char_w = min_font_size * 0.56
    line_h = min_font_size * line_height_mult
    lines = wrap_text_to_width(text, avail_w, char_w)
    needed_h = len(lines) * line_h
    needed_w = max(len(l) * char_w for l in lines) if lines else 0.0

    raise ValueError(
        f"Text '{text}' cannot fit in allocated space (avail_w={avail_w:.1f}px, avail_h={avail_h:.1f}px). "
        f"Requires {needed_w:.1f}x{needed_h:.1f}px even at minimum font size {min_font_size}pt."
    )


# ==============================================================================
# RESOLUTION, SYNCHRONIZATION & COLLISION VALIDATION
# ==============================================================================

def resolve_and_validate(
    events: Union[List[Dict[str, Any]], Dict[str, Any], AnnotationPlan],
    regions: Union[List[Dict[str, Any]], Dict[str, Dict[str, Any]]],
    zones: Union[List[Dict[str, Any]], Dict[str, Dict[str, Any]]],
    transcript: Dict[str, Any],
    image_shape: Optional[Tuple[int, int]] = None,
    sync_offset: float = DEFAULT_SYNC_OFFSET,
    min_event_duration: float = DEFAULT_MIN_EVENT_DURATION,
    min_write_gap: float = DEFAULT_MIN_WRITE_GAP,
    preferred_font_size: float = DEFAULT_MAX_FONT_SIZE,
    min_font_size: float = DEFAULT_MIN_FONT_SIZE,
) -> Dict[str, Any]:
    """Validate, layout, synchronize, and collision-check annotation events.

    Args:
        events: Raw or partially resolved event collection.
        regions: OCR regions (list or dict by ID).
        zones: Free zones (list or dict by ID).
        transcript: Word-level transcript with total duration.
        image_shape: (width, height) of background slide (resolved dynamically if None).
        sync_offset: Audio-visual sync offset (t_start = original - offset).
        min_event_duration: Enforced minimum duration for any event.
        min_write_gap: Enforced gap between consecutive writing events.
        preferred_font_size: Starting font size for write events.
        min_font_size: Floor font size before raising an overflow error.

    Returns:
        Structured validated output ready for deterministic rendering.
    """
    # Normalize regions and zones to dicts by ID
    regions_by_id = {r["id"]: r for r in regions} if isinstance(regions, list) else dict(regions)
    zones_by_id = {z["id"]: z for z in zones} if isinstance(zones, list) else dict(zones)

    # Determine canvas dimensions dynamically
    img_w, img_h = 1024, 570
    if image_shape is not None and image_shape != (1024, 570):
        img_w, img_h = image_shape
    elif isinstance(events, dict) and "image_dimensions" in events:
        dims = events["image_dimensions"]
        img_w = int(dims.get("width", 1024))
        img_h = int(dims.get("height", 570))
    elif image_shape is not None:
        img_w, img_h = image_shape

    # Expand canvas if any OCR region or zone extends beyond baseline
    all_max_x = [float(r["bbox"][2]) for r in regions_by_id.values() if "bbox" in r] + [float(z["bbox"][2]) for z in zones_by_id.values() if "bbox" in z]
    all_max_y = [float(r["bbox"][3]) for r in regions_by_id.values() if "bbox" in r] + [float(z["bbox"][3]) for z in zones_by_id.values() if "bbox" in z]
    if all_max_x:
        img_w = max(img_w, int(math.ceil(max(all_max_x))))
    if all_max_y:
        img_h = max(img_h, int(math.ceil(max(all_max_y))))

    # Scaling factor relative to 1024x570 baseline
    scale_factor = float(img_h) / 570.0

    audio_duration = float(transcript.get("duration", 70.81))

    # Extract raw events list
    if isinstance(events, AnnotationPlan):
        event_items = [e.model_dump() for e in events.events]
    elif isinstance(events, dict):
        event_items = copy.deepcopy(events.get("events", []))
    else:
        event_items = copy.deepcopy(events)

    if not event_items:
        raise ValueError("Cannot validate empty event list")

    processed_events: List[Dict[str, Any]] = []

    # --------------------------------------------------------------------------
    # 1. TIMING SYNCHRONIZATION & DURATION CHECKS
    # --------------------------------------------------------------------------
    for evt in event_items:
        evt_copy = copy.deepcopy(evt)

        # Apply sync_offset exactly once
        if "original_t_start" not in evt_copy:
            orig_start = float(evt_copy["t_start"])
            evt_copy["original_t_start"] = orig_start
            adjusted_start = max(0.0, round(orig_start - sync_offset, 2))
            evt_copy["t_start"] = adjusted_start
            evt_copy["sync_offset_applied"] = sync_offset
        else:
            adjusted_start = float(evt_copy["t_start"])

        # Preserve original_t_end
        if "original_t_end" not in evt_copy:
            evt_copy["original_t_end"] = float(evt_copy["t_end"])

        # Enforce MIN_EVENT_DURATION
        if evt_copy["t_end"] < evt_copy["t_start"] + min_event_duration:
            evt_copy["t_end"] = round(evt_copy["t_start"] + min_event_duration, 2)
            evt_copy["duration_adjusted"] = True

        evt_copy["duration"] = round(evt_copy["t_end"] - evt_copy["t_start"], 2)

        # Verify boundaries against audio duration
        if evt_copy["t_start"] >= audio_duration:
            raise ValueError(
                f"Event '{evt_copy['id']}': t_start ({evt_copy['t_start']}s) starts after audio ended ({audio_duration}s)"
            )
        if evt_copy["t_end"] > audio_duration + 0.1:
            raise ValueError(
                f"Event '{evt_copy['id']}': t_end ({evt_copy['t_end']}s) extends beyond audio duration ({audio_duration}s)"
            )

        processed_events.append(evt_copy)

    # --------------------------------------------------------------------------
    # 2. CHRONOLOGICAL SORTING & WRITING GAPS
    # --------------------------------------------------------------------------
    # Stable sort by adjusted t_start, then anchor index
    processed_events.sort(key=lambda e: (e["t_start"], e.get("anchor_word_index", 0)))

    last_write_end = -1.0
    for evt in processed_events:
        if evt["type"] == "write":
            if last_write_end >= 0.0 and evt["t_start"] < last_write_end + min_write_gap:
                needed_start = round(last_write_end + min_write_gap, 2)
                if needed_start + min_event_duration > audio_duration:
                    raise ValueError(
                        f"Event '{evt['id']}': Cannot satisfy {min_write_gap}s gap between consecutive writes "
                        f"without exceeding audio duration ({audio_duration}s)"
                    )
                shift = round(needed_start - evt["t_start"], 2)
                evt["timing_gap_adjustment"] = shift
                evt["t_start"] = needed_start
                if evt["t_end"] < evt["t_start"] + min_event_duration:
                    evt["t_end"] = round(evt["t_start"] + min_event_duration, 2)
                evt["duration"] = round(evt["t_end"] - evt["t_start"], 2)

            last_write_end = evt["t_end"]

    # --------------------------------------------------------------------------
    # 3. COORDINATE RESOLUTION & SPATIAL LAYOUT
    # --------------------------------------------------------------------------
    # Layout cursors per free zone to stack consecutive writes vertically without overlap
    zone_cursors: Dict[str, float] = {}

    for evt in processed_events:
        etype = evt["type"]
        has_manual_bbox = (
            "resolved_bbox" in evt
            and evt["resolved_bbox"] is not None
            and "local_position" not in evt
            and "layout" not in evt
        )

        # Target-based resolution
        if etype in TARGET_BASED_TYPES:
            if not has_manual_bbox:
                tid = evt.get("target")
                if not tid or tid not in regions_by_id:
                    raise KeyError(f"Event '{evt['id']}': Target region '{tid}' not found in regions metadata")

                target_box = [float(v) for v in regions_by_id[tid]["bbox"]]
                evt["resolved_bbox"] = target_box
                evt["resolved_target_bbox"] = target_box

        # Zone-based resolution (write and draw)
        elif etype in ZONE_BASED_TYPES:
            zid = evt.get("zone")
            if not zid or zid not in zones_by_id:
                raise KeyError(f"Event '{evt['id']}': Free zone '{zid}' not found in zones metadata")

            zone_box = [float(v) for v in zones_by_id[zid]["bbox"]]
            zx1, zy1, zx2, zy2 = zone_box
            zw = zx2 - zx1
            zh = zy2 - zy1
            margin_x = 24.0 * (float(img_w) / 1024.0)
            margin_y = 20.0 * scale_factor
            avail_w = zw - 2 * margin_x

            evt["resolved_zone_bbox"] = zone_box

            if etype == "write":
                text = evt.get("text", "")
                if not text or not text.strip():
                    raise ValueError(f"Event '{evt['id']}': Write event missing text content")

                # Candidate zones to try: requested zone first, then alternative zones ordered by area descending
                other_zones = sorted(
                    [z for z in zones_by_id if z != zid],
                    key=lambda z: (zones_by_id[z].get("area", 0)),
                    reverse=True,
                )
                candidate_zone_ids = [zid] + other_zones

                scaled_pref_font = preferred_font_size * scale_factor
                scaled_min_font = min_font_size * scale_factor

                chosen_layout = None
                chosen_zid = zid

                # Pass 1: Try candidate zones with standard preferred/min font size
                for candidate_zid in candidate_zone_ids:
                    cz_box = [float(v) for v in zones_by_id[candidate_zid]["bbox"]]
                    cz_w = cz_box[2] - cz_box[0]
                    cz_h = cz_box[3] - cz_box[1]
                    cz_margin_x = min(24.0 * (float(img_w) / 1024.0), cz_w * 0.12)
                    cz_margin_y = min(20.0 * scale_factor, cz_h * 0.12)
                    cz_avail_w = cz_w - 2.0 * cz_margin_x

                    if cz_avail_w <= 20.0:
                        continue

                    # Determine vertical start position in candidate_zid
                    c_cursor_y = zone_cursors.get(candidate_zid, cz_box[1] + cz_margin_y)
                    cz_avail_h = cz_box[3] - cz_margin_y - c_cursor_y

                    if cz_avail_h <= 20.0:
                        continue

                    try:
                        lines, f_size, line_h, block_w, block_h = compute_text_layout(
                            text=text,
                            avail_w=cz_avail_w,
                            avail_h=cz_avail_h,
                            preferred_font_size=scaled_pref_font,
                            min_font_size=scaled_min_font,
                        )
                        chosen_layout = (lines, f_size, line_h, block_w, block_h, cz_box, cz_margin_x, cz_margin_y, cz_avail_w, cz_avail_h, c_cursor_y)
                        chosen_zid = candidate_zid
                        break
                    except ValueError:
                        continue

                # Pass 2: If no candidate zone fit at normal font sizes, try relaxing font size and margins
                if chosen_layout is None:
                    for candidate_zid in candidate_zone_ids:
                        cz_box = [float(v) for v in zones_by_id[candidate_zid]["bbox"]]
                        cz_w = cz_box[2] - cz_box[0]
                        cz_h = cz_box[3] - cz_box[1]
                        cz_margin_x = min(12.0 * (float(img_w) / 1024.0), cz_w * 0.06)
                        cz_margin_y = min(12.0 * scale_factor, cz_h * 0.06)
                        cz_avail_w = cz_w - 2.0 * cz_margin_x

                        if cz_avail_w <= 20.0:
                            continue

                        c_cursor_y = zone_cursors.get(candidate_zid, cz_box[1] + cz_margin_y)
                        cz_avail_h = cz_box[3] - cz_margin_y - c_cursor_y

                        if cz_avail_h <= 20.0:
                            continue

                        try:
                            lines, f_size, line_h, block_w, block_h = compute_text_layout(
                                text=text,
                                avail_w=cz_avail_w,
                                avail_h=cz_avail_h,
                                preferred_font_size=scaled_min_font,
                                min_font_size=max(10.0, scaled_min_font * 0.75),
                            )
                            chosen_layout = (lines, f_size, line_h, block_w, block_h, cz_box, cz_margin_x, cz_margin_y, cz_avail_w, cz_avail_h, c_cursor_y)
                            chosen_zid = candidate_zid
                            break
                        except ValueError:
                            continue

                if chosen_layout is None:
                    primary_box = zones_by_id[zid]["bbox"]
                    primary_w = primary_box[2] - primary_box[0]
                    primary_h = primary_box[3] - primary_box[1]
                    primary_avail_w = primary_w - 2.0 * min(24.0 * (float(img_w) / 1024.0), primary_w * 0.12)
                    primary_cursor = zone_cursors.get(zid, primary_box[1] + 20.0 * scale_factor)
                    primary_avail_h = primary_box[3] - 20.0 * scale_factor - primary_cursor
                    raise ValueError(
                        f"Text '{text}' cannot fit in allocated space (avail_w={primary_avail_w:.1f}px, avail_h={primary_avail_h:.1f}px) "
                        f"in zone '{zid}' {primary_box} on slide ({img_w}x{img_h})."
                    )

                lines, f_size, line_h, block_w, block_h, cz_box, cz_margin_x, cz_margin_y, cz_avail_w, cz_avail_h, c_cursor_y = chosen_layout

                if chosen_zid != zid:
                    evt["zone"] = chosen_zid
                    evt["zone_fallback_applied"] = f"Migrated from {zid} to {chosen_zid}"
                    zid = chosen_zid

                zx1, zy1, zx2, zy2 = cz_box
                zw = zx2 - zx1
                zh = zy2 - zy1
                evt["resolved_zone_bbox"] = cz_box

                if has_manual_bbox:
                    pos_x = evt["resolved_bbox"][0]
                    pos_y = evt["resolved_bbox"][1]
                elif evt.get("local_position"):
                    lx, ly = evt["local_position"]
                    if 0.0 <= lx <= 1.0 and 0.0 <= ly <= 1.0:
                        lx *= 100.0
                        ly *= 100.0
                    suggested_y = zy1 + (ly / 100.0) * zh
                    suggested_x = zx1 + (lx / 100.0) * zw
                    pos_y = max(c_cursor_y, min(suggested_y, zy2 - cz_margin_y - block_h))
                    pos_x = max(zx1 + cz_margin_x, min(suggested_x, zx2 - cz_margin_x - block_w))
                else:
                    pos_x = zx1 + cz_margin_x
                    pos_y = c_cursor_y

                evt["resolved_position"] = [round(pos_x, 1), round(pos_y, 1)]
                evt["resolved_bbox"] = [
                    round(pos_x, 1),
                    round(pos_y, 1),
                    round(min(zx2 - cz_margin_x, pos_x + block_w), 1),
                    round(pos_y + block_h, 1),
                ]

                evt["font_size"] = round(f_size, 1)
                evt["line_height"] = round(line_h, 1)
                evt["lines"] = lines
                evt["layout"] = {
                    "lines": lines,
                    "font_size": round(f_size, 1),
                    "line_height": round(line_h, 1),
                    "block_width": round(block_w, 1),
                    "block_height": round(block_h, 1),
                }

                # Advance cursor for subsequent writing events in this zone
                paragraph_gap = max(14.0, f_size * 0.55)
                zone_cursors[zid] = round(pos_y + block_h + paragraph_gap, 1)

                # Requirement 2: Log values for every writing event
                print(
                    f"[WRITE_LAYOUT] Event '{evt['id']}': image=({img_w}x{img_h}), zone='{zid}', "
                    f"zone_bbox={cz_box}, pos=({pos_x:.1f}, {pos_y:.1f}), avail=({cz_avail_w:.1f}x{cz_avail_h:.1f}), "
                    f"text_dim=({block_w:.1f}x{block_h:.1f}), font={f_size:.1f}pt, lines={len(lines)}"
                )

            elif etype == "draw":
                if not evt.get("resolved_bbox"):
                    evt["resolved_bbox"] = zone_box

    # --------------------------------------------------------------------------
    # 4. COLLISION DETECTION & BOUNDARY VERIFICATION
    # --------------------------------------------------------------------------
    for evt in processed_events:
        bx1, by1, bx2, by2 = evt["resolved_bbox"]

        # Check if coordinates are normalized in [0, 1] and scale them to pixels
        if all(0.0 <= float(v) <= 1.0 for v in [bx1, by1, bx2, by2]) and (bx2 > bx1 or by2 > by1):
            bx1 = round(bx1 * img_w, 1)
            by1 = round(by1 * img_h, 1)
            bx2 = round(bx2 * img_w, 1)
            by2 = round(by2 * img_h, 1)
            evt["resolved_bbox"] = [bx1, by1, bx2, by2]

        # Clamp minor subpixel rounding discrepancies within 2px tolerance
        tol = 2.0
        bx1 = max(0.0, bx1) if bx1 >= -tol else bx1
        by1 = max(0.0, by1) if by1 >= -tol else by1
        bx2 = min(float(img_w), bx2) if bx2 <= float(img_w) + tol else bx2
        by2 = min(float(img_h), by2) if by2 <= float(img_h) + tol else by2
        evt["resolved_bbox"] = [round(bx1, 1), round(by1, 1), round(bx2, 1), round(by2, 1)]

        # Check image boundaries against actual dimensions
        if bx1 < 0.0 or by1 < 0.0 or bx2 > float(img_w) or by2 > float(img_h):
            raise ValueError(
                f"Event '{evt['id']}' ({evt['type']}) resolved bbox {evt['resolved_bbox']} "
                f"extends outside slide image boundaries (0, 0, {img_w}, {img_h})"
            )

        # Check free-zone boundary containment for writing events
        if evt["type"] == "write":
            zid = evt["zone"]
            zx1, zy1, zx2, zy2 = zones_by_id[zid]["bbox"]
            if (bx1 < zx1 - 2.0) or (by1 < zy1 - 2.0) or (bx2 > zx2 + 2.0) or (by2 > zy2 + 2.0):
                raise ValueError(
                    f"Event '{evt['id']}' write bounding box {evt['resolved_bbox']} "
                    f"extends outside its allocated free zone '{zid}' {zones_by_id[zid]['bbox']}"
                )

    # Check pairwise spatial collisions between distinct writing steps
    for i, e1 in enumerate(processed_events):
        b1 = e1["resolved_bbox"]
        for j in range(i + 1, len(processed_events)):
            e2 = processed_events[j]
            b2 = e2["resolved_bbox"]

            ix1 = max(b1[0], b2[0])
            iy1 = max(b1[1], b2[1])
            ix2 = min(b1[2], b2[2])
            iy2 = min(b1[3], b2[3])

            if (ix2 > ix1 + 1.0) and (iy2 > iy1 + 1.0):
                # An overlap exists. Check if permitted.
                # Permitted: A highlight or target annotation overlapping its own target
                if e1["type"] in TARGET_BASED_TYPES and e2["type"] in TARGET_BASED_TYPES:
                    continue
                if e1["type"] == "highlight" or e2["type"] == "highlight":
                    continue

                # FORBIDDEN: Two writing events overlapping each other
                if e1["type"] == "write" and e2["type"] == "write":
                    raise ValueError(
                        f"Spatial collision detected between writing events '{e1['id']}' and '{e2['id']}' "
                        f"with intersection box [{ix1}, {iy1}, {ix2}, {iy2}]"
                    )

                # FORBIDDEN: A write event colliding with a target region
                if (e1["type"] == "write" and e2["type"] in TARGET_BASED_TYPES) or (
                    e2["type"] == "write" and e1["type"] in TARGET_BASED_TYPES
                ):
                    raise ValueError(
                        f"Spatial collision: write event overlaps target region between '{e1['id']}' and '{e2['id']}'"
                    )

    # Assemble resolved output structure
    referenced_regions = sorted(list({e["target"] for e in processed_events if e.get("target")}))
    referenced_zones = sorted(list({e["zone"] for e in processed_events if e.get("zone")}))

    return {
        "status": "validated",
        "input_event_count": len(event_items),
        "validated_event_count": len(processed_events),
        "sync_offset_applied": sync_offset,
        "min_event_duration": min_event_duration,
        "min_write_gap": min_write_gap,
        "image_dimensions": {
            "width": img_w,
            "height": img_h,
        },
        "referenced_regions": referenced_regions,
        "referenced_zones": referenced_zones,
        "events": processed_events,
    }


# ==============================================================================
# CLI PIPELINE
# ==============================================================================

def main(argv: Optional[List[str]] = None) -> int:
    """CLI entrypoint for annotation validation and layout."""
    parser = argparse.ArgumentParser(
        prog="pw-annotator.validate",
        description="Validate, layout, synchronize, and collision-check annotation plans.",
    )
    parser.add_argument(
        "--input",
        default=None,
        help="Input annotations JSON path (default: build/annotations.gemini.json if exists else build/annotations.json)",
    )
    parser.add_argument(
        "--output",
        default="build/annotations.resolved.json",
        help="Output resolved JSON path (default: build/annotations.resolved.json)",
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
        "--image",
        default=None,
        help="Path to slide image to detect dimensions dynamically",
    )
    parser.add_argument(
        "--sync-offset",
        type=float,
        default=DEFAULT_SYNC_OFFSET,
        help=f"Sync offset in seconds (default: {DEFAULT_SYNC_OFFSET})",
    )
    parser.add_argument(
        "--min-duration",
        type=float,
        default=DEFAULT_MIN_EVENT_DURATION,
        help=f"Minimum event duration (default: {DEFAULT_MIN_EVENT_DURATION})",
    )
    parser.add_argument(
        "--min-write-gap",
        type=float,
        default=DEFAULT_MIN_WRITE_GAP,
        help=f"Minimum gap between writing events (default: {DEFAULT_MIN_WRITE_GAP})",
    )

    args = parser.parse_args(argv)

    # Determine default input path
    input_path = args.input
    if input_path is None:
        if os.path.isfile("build/annotations.gemini.json") and os.path.isfile("build/annotations.json"):
            if os.path.getmtime("build/annotations.gemini.json") > os.path.getmtime("build/annotations.json"):
                input_path = "build/annotations.gemini.json"
            else:
                input_path = "build/annotations.json"
        elif os.path.isfile("build/annotations.gemini.json"):
            input_path = "build/annotations.gemini.json"
        else:
            input_path = "build/annotations.json"

    try:
        annotations_data = load_json_file(input_path, "Annotations Input")
        regions_data = load_json_file(args.regions, "Regions")
        zones_data = load_json_file(args.free_zones, "Free Zones")
        transcript_data = load_json_file(args.transcript, "Transcript")

        img_shape = None
        if args.image and os.path.isfile(args.image):
            im = cv2.imread(args.image)
            if im is not None:
                img_shape = (im.shape[1], im.shape[0])

        result = resolve_and_validate(
            events=annotations_data,
            regions=regions_data,
            zones=zones_data,
            transcript=transcript_data,
            image_shape=img_shape,
            sync_offset=args.sync_offset,
            min_event_duration=args.min_duration,
            min_write_gap=args.min_write_gap,
        )

        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        print("=" * 76)
        print("PW-Annotator: Phase 5 Annotation Validation & Layout Complete")
        print("=" * 76)
        print(f"Input File:              {input_path}")
        print(f"Validated Events:        {result['validated_event_count']}")
        print(f"Sync Offset Applied:     {result['sync_offset_applied']}s")
        print(f"Referenced Regions:      {', '.join(result['referenced_regions'])}")
        print(f"Referenced Free Zones:   {', '.join(result['referenced_zones'])}")
        print("-" * 76)
        print(f"{'ID':<8} {'Type':<11} {'t_start':<8} {'t_end':<8} {'Font':<6} {'Resolved BBox':<24} {'Text'}")
        print("-" * 76)
        for e in result["events"]:
            f_str = f"{e['font_size']}pt" if "font_size" in e else "-"
            bbox_str = f"[{int(e['resolved_bbox'][0])},{int(e['resolved_bbox'][1])}..{int(e['resolved_bbox'][2])},{int(e['resolved_bbox'][3])}]"
            txt = e.get("text") or "-"
            if len(txt) > 20:
                txt = txt[:18] + ".."
            print(f"{e['id']:<8} {e['type']:<11} {e['t_start']:<8.2f} {e['t_end']:<8.2f} {f_str:<6} {bbox_str:<24} {txt}")
        print("=" * 76)
        print(f"Resolved output saved to: {args.output}")

        return 0

    except Exception as e:
        print(f"❌ Validation error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
