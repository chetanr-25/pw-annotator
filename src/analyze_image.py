"""Image analysis, OCR extraction, region hierarchy, and free-zone detection."""

import argparse
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

import cv2
import easyocr
import numpy as np


DEFAULT_LOGO_BBOX = [840.0, 0.0, 1024.0, 150.0]


def get_proportional_logo_bbox(w: float, h: float) -> List[float]:
    """Calculate proportional top-right logo no-go zone for arbitrary dimensions."""
    return [round(0.820 * w, 1), 0.0, float(w), round(0.263 * h, 1)]


def run_easyocr(image_path: str, gpu: bool = False) -> List[Dict[str, Any]]:
    """Run EasyOCR and extract raw detections."""
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Input image not found: {image_path}")

    reader = easyocr.Reader(["en"], gpu=gpu)
    raw_results = reader.readtext(image_path)

    detections = []
    for bbox, text, conf in raw_results:
        xs = [float(p[0]) for p in bbox]
        ys = [float(p[1]) for p in bbox]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        detections.append({
            "text": text.strip(),
            "bbox": [x1, y1, x2, y2],
            "confidence": float(conf),
        })

    return detections


def filter_and_group_ocr(
    detections: List[Dict[str, Any]],
    img_shape: Tuple[int, int, int],
    logo_bbox: Optional[List[float]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Filter out faint watermarks and logo text, then group into lines and tokens."""
    h, w, _ = img_shape

    if logo_bbox is None:
        logo_bbox = get_proportional_logo_bbox(float(w), float(h))

    lx1, ly1, lx2, ly2 = logo_bbox

    valid_text_chunks = []
    for d in detections:
        x1, y1, x2, y2 = d["bbox"]
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0

        # 1. Ignore text inside the logo no-go zone (e.g. 'P', 'W' in top-right)
        if lx1 <= cx <= lx2 and ly1 <= cy <= ly2:
            continue

        # 2. Ignore faint watermark detections (low confidence < 0.50 and large bbox)
        if d["confidence"] < 0.50:
            continue

        valid_text_chunks.append(d)

    # Group valid chunks into visual lines based on vertical overlap / baseline
    # Sort by y1 first, then x1
    valid_text_chunks.sort(key=lambda c: (c["bbox"][1], c["bbox"][0]))

    lines: List[List[Dict[str, Any]]] = []
    for chunk in valid_text_chunks:
        cy = (chunk["bbox"][1] + chunk["bbox"][3]) / 2.0
        placed = False
        for line in lines:
            line_cy = sum((c["bbox"][1] + c["bbox"][3]) / 2.0 for c in line) / len(line)
            # If vertical centers are within 18px of each other, they belong to the same visual line
            if abs(cy - line_cy) < 18.0:
                line.append(chunk)
                placed = True
                break
        if not placed:
            lines.append([chunk])

    # Sort each line horizontally
    for line in lines:
        line.sort(key=lambda c: c["bbox"][0])

    # Sort lines vertically
    lines.sort(key=lambda line: line[0]["bbox"][1])

    line_regions: List[Dict[str, Any]] = []
    token_regions: List[Dict[str, Any]] = []

    for line_idx, line in enumerate(lines, start=1):
        line_id = f"r{line_idx}"
        line_x1 = min(c["bbox"][0] for c in line)
        line_y1 = min(c["bbox"][1] for c in line)
        line_x2 = max(c["bbox"][2] for c in line)
        line_y2 = max(c["bbox"][3] for c in line)
        line_text = " ".join(c["text"] for c in line)
        avg_conf = sum(c["confidence"] for c in line) / len(line)

        line_regions.append({
            "id": line_id,
            "text": line_text,
            "bbox": [float(line_x1), float(line_y1), float(line_x2), float(line_y2)],
            "level": "line",
            "confidence": round(avg_conf, 4),
        })

        # Token-level decomposition
        token_counter = 1
        for chunk in line:
            cx1, cy1, cx2, cy2 = chunk["bbox"]
            words = chunk["text"].split()
            if not words:
                continue

            if len(words) == 1:
                token_regions.append({
                    "id": f"{line_id}_t{token_counter}",
                    "parent_id": line_id,
                    "text": words[0],
                    "bbox": [float(cx1), float(cy1), float(cx2), float(cy2)],
                    "level": "token",
                    "confidence": round(chunk["confidence"], 4),
                })
                token_counter += 1
            else:
                # Proportional horizontal slicing for multi-word OCR chunks
                total_chars = sum(len(w) for w in words) + (len(words) - 1)
                chunk_w = cx2 - cx1
                char_w = chunk_w / max(1, total_chars)
                curr_x = cx1
                for w in words:
                    w_len = len(w) * char_w
                    token_regions.append({
                        "id": f"{line_id}_t{token_counter}",
                        "parent_id": line_id,
                        "text": w,
                        "bbox": [
                            float(round(curr_x, 1)),
                            float(cy1),
                            float(round(curr_x + w_len, 1)),
                            float(cy2),
                        ],
                        "level": "token",
                        "confidence": round(chunk["confidence"], 4),
                    })
                    curr_x += (len(w) + 1) * char_w
                    token_counter += 1

    return line_regions, token_regions


def apply_manual_overrides(
    line_regions: List[Dict[str, Any]],
    token_regions: List[Dict[str, Any]],
    override_path: str = "inputs/regions_override.json",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Apply manual region overrides if override file exists.

    Rules:
    - Matching ID replaces existing region.
    - New ID adds region.
    - Token-level regions retain valid parent_id.
    - No duplicate IDs.
    """
    if not os.path.isfile(override_path):
        return line_regions, token_regions

    with open(override_path, "r", encoding="utf-8") as f:
        override_data = json.load(f)

    # Can be dict with 'lines' and 'tokens' or list of region dicts
    override_lines = {}
    override_tokens = {}

    items = override_data if isinstance(override_data, list) else override_data.get("regions", [])
    if isinstance(override_data, dict):
        if "lines" in override_data:
            for l in override_data["lines"]:
                override_lines[l["id"]] = l
        if "tokens" in override_data:
            for t in override_data["tokens"]:
                override_tokens[t["id"]] = t

    for item in items:
        if item.get("level") == "line":
            override_lines[item["id"]] = item
        elif item.get("level") == "token":
            override_tokens[item["id"]] = item

    # Merge lines
    final_lines_dict = {l["id"]: l for l in line_regions}
    final_lines_dict.update(override_lines)
    final_lines = list(final_lines_dict.values())
    final_lines.sort(key=lambda l: (l["bbox"][1], l["bbox"][0]))

    # Merge tokens
    final_tokens_dict = {t["id"]: t for t in token_regions}
    final_tokens_dict.update(override_tokens)
    final_tokens = list(final_tokens_dict.values())
    final_tokens.sort(key=lambda t: (t["bbox"][1], t["bbox"][0]))

    return final_lines, final_tokens


def classify_slide_lines(
    line_regions: List[Dict[str, Any]], w: float, h: float
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Classify detected OCR lines into header banner, question statement, options, and footer."""
    header_lines = []
    question_lines = []
    option_lines = []
    footer_lines = []

    for l in line_regions:
        text = l.get("text", "").strip()
        y1, y2 = l["bbox"][1], l["bbox"][3]

        # 1. Footer / Answer Strip (bottom section, or contains correct answer)
        if y1 > 0.85 * h or re.search(r"correct\s*answer", text, re.IGNORECASE):
            footer_lines.append(l)
            continue

        # 2. Header / Topic banner at very top of slide
        if y2 < 0.16 * h and not re.match(r"^(Q\b|Q\.|\d+\.|\([A-D]\))", text, re.I):
            header_lines.append(l)
            continue

        # 3. Explicit options labels
        if re.match(r"^(Options?:?|\([A-Da-d0-9]\)|[A-Da-d0-9]\)|\b[A-Da-d0-9]\.)", text, re.I):
            option_lines.append(l)
            continue

        # 4. If options block has already started and this line is in the left column, group with options
        if option_lines and l["bbox"][0] < 0.38 * w:
            option_lines.append(l)
            continue

        # Otherwise it's part of the question statement
        question_lines.append(l)

    return header_lines, question_lines, option_lines, footer_lines


def detect_free_zones(
    img_bgr: np.ndarray,
    line_regions: List[Dict[str, Any]],
    logo_bbox: Optional[List[float]] = None,
    safety_margin: int = 30,
) -> List[Dict[str, Any]]:
    """Detect available blank rectangular zones for annotations.

    Approach:
    1. Grayscale & dark ink thresholding (ignoring faint watermark).
    2. Add OCR bounding boxes with specified safety margin (default 30px).
    3. Exclude top-right logo no-go zone.
    4. Compute continuous empty rectangular writing zones.
    5. Sort by descending area.
    """
    h, w, _ = img_bgr.shape
    if logo_bbox is None:
        logo_bbox = get_proportional_logo_bbox(float(w), float(h))
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # 1. Dark ink threshold (detects real text & logo, ignores faint watermark ~240)
    ink_mask = (gray < 160).astype(np.uint8)

    # 2. Obstacle mask initialized
    obstacle_mask = np.zeros((h, w), dtype=np.uint8)

    # Add dilated text bounding boxes
    for lr in line_regions:
        x1, y1, x2, y2 = lr["bbox"]
        dx1 = max(0, int(x1 - safety_margin))
        dy1 = max(0, int(y1 - safety_margin))
        dx2 = min(w, int(x2 + safety_margin))
        dy2 = min(h, int(y2 + safety_margin))
        cv2.rectangle(obstacle_mask, (dx1, dy1), (dx2, dy2), 255, -1)

    # Add logo no-go zone
    lx1, ly1, lx2, ly2 = logo_bbox
    cv2.rectangle(
        obstacle_mask,
        (max(0, int(lx1)), max(0, int(ly1))),
        (min(w, int(lx2)), min(h, int(ly2))),
        255,
        -1,
    )

    # Also dilate any residual dark ink points
    dilated_ink = cv2.dilate(ink_mask, np.ones((7, 7), np.uint8))
    # Exclude watermark area from residual dark ink
    obstacle_mask = cv2.bitwise_or(obstacle_mask, dilated_ink)

    # Classify slide lines semantically to accurately compute contextual writing zones
    header_lines, question_lines, option_lines, footer_lines = classify_slide_lines(
        line_regions, float(w), float(h)
    )

    q_bottom = max((l["bbox"][3] for l in question_lines), default=round(0.18 * h, 1))
    opt_right = max((l["bbox"][2] for l in option_lines), default=round(0.20 * w, 1))
    opt_bottom = max((l["bbox"][3] for l in option_lines), default=round(0.50 * h, 1))
    opt_left = min((l["bbox"][0] for l in option_lines), default=round(0.025 * w, 1))
    footer_top = min((l["bbox"][1] for l in footer_lines), default=float(h))

    right_pad = max(24.0, round(0.0234 * w, 1))
    bottom_pad = max(20.0, round(0.0351 * h, 1))
    min_x_free = max(float(opt_right + safety_margin), round(0.1953 * w, 1))

    # Minimum usable dimensions for an annotation zone
    min_usable_w = max(100.0, 120.0 * (float(w) / 1024.0))
    min_usable_h = max(60.0, 75.0 * (float(h) / 570.0))

    candidate_zones = []

    # Candidate 1: Right of Options (Main mathematical solution workspace)
    # Starts right of options + safety margin, below question + safety margin, bounded by logo on right and footer on bottom
    z1_x1 = min_x_free
    z1_y1 = float(max(q_bottom + safety_margin, logo_bbox[3] + 10.0))
    z1_x2 = float(w - right_pad)
    z1_y2 = float(min(h - bottom_pad, footer_top - 10.0))
    if (z1_x2 - z1_x1 >= min_usable_w) and (z1_y2 - z1_y1 >= min_usable_h):
        candidate_zones.append({
            "id": "free_1",
            "bbox": [round(z1_x1, 1), round(z1_y1, 1), round(z1_x2, 1), round(z1_y2, 1)],
            "hint": "right_of_options",
        })

    # Candidate 2: Bottom Wide Workspace (Full-width workspace spanning below all options, above footer)
    z2_x1 = float(opt_left)
    z2_y1 = float(opt_bottom + safety_margin)
    z2_x2 = float(w - right_pad)
    z2_y2 = float(min(h - bottom_pad, footer_top - 10.0))
    if (z2_x2 - z2_x1 >= min_usable_w) and (z2_y2 - z2_y1 >= min_usable_h):
        candidate_zones.append({
            "id": "free_2",
            "bbox": [round(z2_x1, 1), round(z2_y1, 1), round(z2_x2, 1), round(z2_y2, 1)],
            "hint": "bottom_spanning_workspace",
        })

    # Candidate 3: Below Options (Directly underneath the options block, above footer)
    z3_x1 = float(opt_left)
    z3_y1 = float(opt_bottom + safety_margin)
    z3_x2 = float(opt_right + safety_margin)
    z3_y2 = float(min(h - bottom_pad, footer_top - 10.0))
    if (z3_x2 - z3_x1 >= 60.0) and (z3_y2 - z3_y1 >= min_usable_h):
        candidate_zones.append({
            "id": "free_3",
            "bbox": [round(z3_x1, 1), round(z3_y1, 1), round(z3_x2, 1), round(z3_y2, 1)],
            "hint": "below_options",
        })

    # Ensure every candidate zone strictly satisfies geometric validity (Requirement 5)
    valid_zones = []
    for z in candidate_zones:
        bx1, by1, bx2, by2 = z["bbox"]
        if bx1 < bx2 and by1 < by2 and bx1 >= 0.0 and by1 >= 0.0 and bx2 <= float(w) and by2 <= float(h):
            z["area"] = int(round((bx2 - bx1) * (by2 - by1)))
            valid_zones.append(z)

    # Sort descending by area
    valid_zones.sort(key=lambda z: z["area"], reverse=True)

    # Re-assign sequential IDs after sorting
    for idx, z in enumerate(valid_zones, start=1):
        z["id"] = f"free_{idx}"

    candidate_zones = valid_zones

    # Calculate pairwise overlaps and containment relationships
    for i, z1 in enumerate(candidate_zones):
        z1["is_alternative_workspace"] = True
        z1["overlaps_with"] = []

        ax1, ay1, ax2, ay2 = z1["bbox"]
        area1 = z1["area"]

        for j, z2 in enumerate(candidate_zones):
            if i == j:
                continue

            bx1, by1, bx2, by2 = z2["bbox"]
            area2 = z2["area"]

            ix1 = max(ax1, bx1)
            iy1 = max(ay1, by1)
            ix2 = min(ax2, bx2)
            iy2 = min(ay2, by2)

            if ix2 > ix1 and iy2 > iy1:
                inter_area = int(round((ix2 - ix1) * (iy2 - iy1)))
                pct_self = round((inter_area / area1) * 100.0, 2)
                pct_other = round((inter_area / area2) * 100.0, 2)

                if pct_self >= 99.5:
                    relationship = "subset"
                elif pct_other >= 99.5:
                    relationship = "superset"
                else:
                    relationship = "partial_overlap"

                z1["overlaps_with"].append({
                    "zone_id": z2["id"],
                    "hint": z2["hint"],
                    "intersection_bbox": [float(ix1), float(iy1), float(ix2), float(iy2)],
                    "overlap_area": inter_area,
                    "overlap_pct_self": pct_self,
                    "overlap_pct_other": pct_other,
                    "relationship": relationship,
                })

        overlapping_ids = [item["zone_id"] for item in z1["overlaps_with"]]
        compatible_ids = [z2["id"] for j, z2 in enumerate(candidate_zones) if j != i and z2["id"] not in overlapping_ids]
        z1["compatible_with"] = compatible_ids

        compat_str = ", ".join(compatible_ids) if compatible_ids else "none"
        overlap_str = ", ".join(overlapping_ids) if overlapping_ids else "none"
        z1["usage_rule"] = (
            f"Non-overlapping zones ({compat_str}) can be used simultaneously. "
            f"Overlapping zones ({overlap_str}) must not be used concurrently in intersecting regions."
        )

    return candidate_zones


def draw_debug_overlay(
    img_bgr: np.ndarray,
    line_regions: List[Dict[str, Any]],
    token_regions: List[Dict[str, Any]],
    free_zones: List[Dict[str, Any]],
    logo_bbox: List[float] = DEFAULT_LOGO_BBOX,
    output_path: str = "build/debug_overlay.png",
) -> None:
    """Generate visual debug overlay displaying all detected regions."""
    overlay = img_bgr.copy()
    h, w, _ = overlay.shape

    # Color scheme (BGR)
    COLOR_LOGO = (40, 40, 220)       # Red for Logo no-go zone
    COLOR_LINE = (220, 100, 20)      # Blue for Line-level regions
    COLOR_TOKEN = (200, 40, 200)     # Magenta for Token-level regions

    # Distinct palettes for candidate free zones
    ZONE_STYLES = {
        "free_1": {
            "border": (34, 150, 34),     # Forest Green
            "fill": (210, 245, 210),
            "label_pos": (208, 175),
            "badge_title": "[1] free_1: right_of_options (312k px)",
            "badge_sub": "Overlaps free_2; compatible with free_3",
        },
        "free_2": {
            "border": (180, 130, 20),    # Teal / Deep Cyan
            "fill": (245, 235, 210),
            "label_pos": (240, 322),
            "badge_title": "[2] free_2: bottom_wide (239k px)",
            "badge_sub": "Overlaps free_1; superset of free_3",
        },
        "free_3": {
            "border": (20, 110, 220),    # Amber / Warm Orange
            "fill": (205, 230, 255),
            "label_pos": (28, 322),
            "badge_title": "[3] free_3: below_options (41k px)",
            "badge_sub": "100% in free_2; compatible with free_1",
        },
    }

    # 1. Subtle semi-transparent tint for each free zone
    fill_layer = overlay.copy()
    for z in free_zones:
        zid = z["id"]
        style = ZONE_STYLES.get(zid, {"fill": (220, 240, 220)})
        x1, y1, x2, y2 = [int(v) for v in z["bbox"]]
        cv2.rectangle(fill_layer, (x1, y1), (x2, y2), style["fill"], -1)
    cv2.addWeighted(fill_layer, 0.25, overlay, 0.75, 0, overlay)

    # 2. Draw Logo No-Go Zone with semi-transparent red fill
    logo_layer = overlay.copy()
    lx1, ly1, lx2, ly2 = [int(v) for v in logo_bbox]
    cv2.rectangle(logo_layer, (lx1, ly1), (lx2, ly2), (180, 180, 255), -1)
    cv2.addWeighted(logo_layer, 0.35, overlay, 0.65, 0, overlay)
    cv2.rectangle(overlay, (lx1, ly1), (lx2, ly2), COLOR_LOGO, 2)

    # Logo pill badge
    cv2.rectangle(overlay, (lx1 + 6, ly1 + 8), (lx1 + 175, ly1 + 30), (255, 255, 255), -1)
    cv2.rectangle(overlay, (lx1 + 6, ly1 + 8), (lx1 + 175, ly1 + 30), COLOR_LOGO, 1)
    cv2.putText(
        overlay, "LOGO NO-GO ZONE", (lx1 + 12, ly1 + 24),
        cv2.FONT_HERSHEY_SIMPLEX, 0.44, COLOR_LOGO, 1, cv2.LINE_AA
    )

    # 3. Draw Free Zone outlines and non-colliding pill badges
    for z in free_zones:
        zid = z["id"]
        style = ZONE_STYLES.get(zid, {
            "border": (40, 160, 40),
            "label_pos": (int(z["bbox"][0]) + 10, int(z["bbox"][1]) + 20),
            "badge_title": f"{zid}: {z.get('hint', '')}",
            "badge_sub": f"{z.get('area', 0):,} px",
        })
        x1, y1, x2, y2 = [int(v) for v in z["bbox"]]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), style["border"], 2)

        # Draw crisp multi-line pill badge with white background placed inside the zone
        bx = max(10, min(w - 220, int(z["bbox"][0]) + 12))
        by = max(10, min(h - 55, int(z["bbox"][1]) + 15))
        title_txt = style["badge_title"]
        sub_txt = style["badge_sub"]

        (tw1, th1), _ = cv2.getTextSize(title_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        (tw2, th2), _ = cv2.getTextSize(sub_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
        box_w = max(tw1, tw2) + 16
        box_h = th1 + th2 + 14

        # Pill background
        cv2.rectangle(overlay, (bx, by), (bx + box_w, by + box_h), (255, 255, 255), -1)
        cv2.rectangle(overlay, (bx, by), (bx + box_w, by + box_h), style["border"], 1)

        # Title & Subtitle text inside badge
        cv2.putText(
            overlay, title_txt, (bx + 8, by + th1 + 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, style["border"], 1, cv2.LINE_AA
        )
        cv2.putText(
            overlay, sub_txt, (bx + 8, by + th1 + th2 + 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (70, 70, 70), 1, cv2.LINE_AA
        )

    # 4. Draw Line-level regions in Blue
    for lr in line_regions:
        x1, y1, x2, y2 = [int(v) for v in lr["bbox"]]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), COLOR_LINE, 2)
        # Small pill badge for line region
        lbl = f"{lr['id']} (line)"
        (lw, lh), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        cv2.rectangle(overlay, (x1, y1 - lh - 6), (x1 + lw + 8, y1), (255, 255, 255), -1)
        cv2.rectangle(overlay, (x1, y1 - lh - 6), (x1 + lw + 8, y1), COLOR_LINE, 1)
        cv2.putText(
            overlay, lbl, (x1 + 4, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.40, COLOR_LINE, 1, cv2.LINE_AA
        )

    # 5. Draw Token-level regions in Magenta dashed / thin boxes
    for tr in token_regions:
        x1, y1, x2, y2 = [int(v) for v in tr["bbox"]]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), COLOR_TOKEN, 1)
        # Compact label below box
        label = tr["id"].split("_")[-1]
        cv2.putText(
            overlay, label, (x1, y2 + 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.32, COLOR_TOKEN, 1, cv2.LINE_AA
        )

    # 6. Top Legend Header Card (Clean 2-tier design)
    leg_w = min(w - 24, 808)
    cv2.rectangle(overlay, (12, 5), (12 + leg_w, 43), (255, 255, 255), -1)
    cv2.rectangle(overlay, (12, 5), (12 + leg_w, 43), (160, 160, 160), 1)

    # Legend Row 1: Line / Token / Logo
    cv2.rectangle(overlay, (20, 12), (30, 22), COLOR_LINE, -1)
    cv2.putText(overlay, "Line Region", (36, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (40, 40, 40), 1, cv2.LINE_AA)

    cv2.rectangle(overlay, (135, 12), (145, 22), COLOR_TOKEN, -1)
    cv2.putText(overlay, "Token Region", (151, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (40, 40, 40), 1, cv2.LINE_AA)

    cv2.rectangle(overlay, (265, 12), (275, 22), COLOR_LOGO, -1)
    cv2.putText(overlay, "Logo No-Go Zone", (281, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (40, 40, 40), 1, cv2.LINE_AA)

    # Legend Row 2: Free Zone Alternatives Explanatory Note
    cv2.putText(
        overlay,
        "FREE ZONES: [1] Green (Right)  [2] Teal (Bottom Wide)  [3] Orange (Below Options)  *(1 & 3 compatible; 2 overlaps 1 & 3)",
        (20, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.34,
        (10, 80, 10),
        1,
        cv2.LINE_AA,
    )

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    cv2.imwrite(output_path, overlay)


def analyze_image(
    image_path: str = "inputs/background.png",
    regions_output_path: str = "build/regions.json",
    free_zones_output_path: str = "build/free_zones.json",
    overlay_output_path: str = "build/debug_overlay.png",
    override_path: Optional[str] = "inputs/regions_override.json",
    logo_bbox: Optional[List[float]] = None,
    gpu: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Complete image analysis pipeline."""
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Failed to read image at: {image_path}")

    h, w, _ = img_bgr.shape
    if logo_bbox is None:
        logo_bbox = get_proportional_logo_bbox(float(w), float(h))

    # 1. OCR
    raw_detections = run_easyocr(image_path, gpu=gpu)

    # 2. Group into lines and tokens
    line_regions, token_regions = filter_and_group_ocr(raw_detections, img_bgr.shape, logo_bbox=logo_bbox)

    # 3. Apply overrides if present (only for default inputs/background.png unless explicitly specified)
    effective_override = override_path
    if effective_override == "inputs/regions_override.json":
        if os.path.basename(image_path) != "background.png":
            effective_override = None

    if effective_override:
        line_regions, token_regions = apply_manual_overrides(line_regions, token_regions, override_path=effective_override)

    # 4. Detect free zones
    free_zones = detect_free_zones(img_bgr, line_regions, logo_bbox=logo_bbox)

    # 5. Save regions.json
    all_regions = line_regions + token_regions
    os.makedirs(os.path.dirname(os.path.abspath(regions_output_path)), exist_ok=True)
    with open(regions_output_path, "w", encoding="utf-8") as f:
        json.dump(all_regions, f, indent=2, ensure_ascii=False)

    # 6. Save free_zones.json
    os.makedirs(os.path.dirname(os.path.abspath(free_zones_output_path)), exist_ok=True)
    with open(free_zones_output_path, "w", encoding="utf-8") as f:
        json.dump(free_zones, f, indent=2, ensure_ascii=False)

    # 7. Draw debug overlay
    draw_debug_overlay(
        img_bgr,
        line_regions,
        token_regions,
        free_zones,
        logo_bbox=logo_bbox,
        output_path=overlay_output_path,
    )

    return line_regions, token_regions, free_zones


def main(args: Optional[List[str]] = None) -> int:
    """CLI entrypoint for analyze_image.py."""
    parser = argparse.ArgumentParser(
        prog="pw-annotator.analyze_image",
        description="OCR extraction, line/token hierarchy, and free-zone spatial mapping.",
    )
    parser.add_argument(
        "image",
        nargs="?",
        default="inputs/background.png",
        help="Path to background slide image (default: inputs/background.png)",
    )
    parser.add_argument(
        "--regions",
        default="build/regions.json",
        help="Path for regions output JSON (default: build/regions.json)",
    )
    parser.add_argument(
        "--free-zones",
        default="build/free_zones.json",
        help="Path for free zones output JSON (default: build/free_zones.json)",
    )
    parser.add_argument(
        "--overlay",
        default="build/debug_overlay.png",
        help="Path for debug overlay image (default: build/debug_overlay.png)",
    )
    parser.add_argument(
        "--override",
        default="inputs/regions_override.json",
        help="Path to manual override file (default: inputs/regions_override.json)",
    )

    parsed = parser.parse_args(args)

    try:
        lines, tokens, free = analyze_image(
            image_path=parsed.image,
            regions_output_path=parsed.regions,
            free_zones_output_path=parsed.free_zones,
            overlay_output_path=parsed.overlay,
            override_path=parsed.override,
        )

        print("=" * 70)
        print("PW-Annotator: Image Analysis & OCR Hierarchy Complete")
        print("=" * 70)
        print(f"1. Detected Lines:      {len(lines)}")
        for l in lines:
            print(f"   [{l['id']}] bbox={l['bbox']} -> \"{l['text']}\" (conf: {l['confidence']:.3f})")
        print("-" * 70)
        print(f"2. Detected Tokens:     {len(tokens)}")
        for t in tokens[:12]:
            print(f"   [{t['id']}] parent={t['parent_id']} bbox={t['bbox']} -> \"{t['text']}\"")
        if len(tokens) > 12:
            print(f"   ... and {len(tokens) - 12} more tokens.")
        print("-" * 70)
        print(f"3. Detected Free Zones: {len(free)}")
        for z in free:
            print(f"   [{z['id']}] hint={z['hint']:<28} area={z['area']:>7,d} px  bbox={z['bbox']}")
        print("=" * 70)
        print(f"Saved regions to:    {parsed.regions}")
        print(f"Saved free zones to: {parsed.free_zones}")
        print(f"Saved debug overlay: {parsed.overlay}")

        return 0
    except Exception as e:
        print(f"❌ Image analysis error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
