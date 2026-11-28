"""Humanized stroke generation for PW-Annotator.

Provides reusable stroke-generation functions that convert annotation events
into natural, hand-drawn vector stroke paths with realistic teacher whiteboard dynamics.

Features:
- Single-stroke handwriting via HersheyFonts ('futural') with procedural math fallbacks.
- Natural thickness variations between downstrokes and horizontal/upward strokes.
- Chaikin corner-cutting smoothing for natural pen trajectories.
- Per-character baseline, rotation, and size jitter with proper breathing room.
- Inter-character and inter-stroke pen-up pauses (40-90 ms).
- Rough.js style sketch effects for diagram primitives with proportional geometry.
- Curved arrow shafts meeting arrowheads seamlessly.
- Hand-drawn box with organic edge wobble and corner overshoots.
- Deterministic pseudo-randomness strictly seeded from event IDs.
"""

from dataclasses import dataclass, field
import hashlib
import math
import random
from typing import Any, Dict, List, Optional, Tuple, Union

import HersheyFonts

# Global font cache for HersheyFonts
_HERSHEY_FONTS: Optional[HersheyFonts.HersheyFonts] = None


def get_hershey_font() -> HersheyFonts.HersheyFonts:
    """Lazy-load and cache the futural Hershey single-stroke font."""
    global _HERSHEY_FONTS
    if _HERSHEY_FONTS is None:
        hf = HersheyFonts.HersheyFonts()
        hf.load_default_font("futural")
        _HERSHEY_FONTS = hf
    return _HERSHEY_FONTS


@dataclass
class StrokePath:
    """A single continuous pen stroke path."""

    points: List[Tuple[float, float]] = field(default_factory=list)
    thickness: float = 3.0
    color: Tuple[int, int, int] = (25, 25, 25)  # RGB 0-255
    alpha: float = 1.0  # 0.0 - 1.0
    pen_up_delay: float = 0.05  # Pause before this stroke begins (seconds)
    is_highlight: bool = False
    is_dashed: bool = False

    def length(self) -> float:
        """Calculate total euclidean length of this stroke path."""
        if len(self.points) < 2:
            return 1.0  # Minimum length for single points / dots
        total = 0.0
        for i in range(len(self.points) - 1):
            x1, y1 = self.points[i]
            x2, y2 = self.points[i + 1]
            total += math.hypot(x2 - x1, y2 - y1)
        return max(1.0, total)


def get_rng(seed_val: Union[int, str, None]) -> random.Random:
    """Create a deterministic PRNG seeded from integer or string."""
    if seed_val is None:
        return random.Random(42)
    if isinstance(seed_val, str):
        h = hashlib.sha256(seed_val.encode("utf-8")).hexdigest()
        seed_int = int(h[:12], 16)
        return random.Random(seed_int)
    return random.Random(int(seed_val))


def parse_hex_color(
    color_val: Union[str, Tuple[int, int, int], None],
    default: Tuple[int, int, int] = (25, 25, 25),
) -> Tuple[int, int, int]:
    """Parse color string (#RRGGBB or tuple) into RGB (0-255)."""
    if isinstance(color_val, (tuple, list)) and len(color_val) >= 3:
        return (int(color_val[0]), int(color_val[1]), int(color_val[2]))
    if not isinstance(color_val, str):
        return default
    s = color_val.strip().lstrip("#")
    try:
        if len(s) == 6:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
        elif len(s) == 3:
            return (int(s[0] * 2, 16), int(s[1] * 2, 16), int(s[2] * 2, 16))
    except Exception:
        pass
    return default


def chaikin_smooth(
    points: List[Tuple[float, float]], iterations: int = 1
) -> List[Tuple[float, float]]:
    """Chaikin's corner cutting algorithm for smooth hand-drawn curves."""
    if len(points) <= 2 or iterations <= 0:
        return list(points)
    pts = list(points)
    for _ in range(iterations):
        new_pts = [pts[0]]
        for i in range(len(pts) - 1):
            p0 = pts[i]
            p1 = pts[i + 1]
            q = (0.75 * p0[0] + 0.25 * p1[0], 0.75 * p0[1] + 0.25 * p1[1])
            r = (0.25 * p0[0] + 0.75 * p1[0], 0.25 * p0[1] + 0.75 * p1[1])
            new_pts.extend([q, r])
        new_pts.append(pts[-1])
        pts = new_pts
    return pts


# ==============================================================================
# 1. HIGHLIGHT
# ==============================================================================


def generate_highlight_strokes(
    bbox: List[float],
    seed: Union[int, str] = 0,
    color: Tuple[int, int, int] = (255, 229, 0),
    alpha: float = 0.35,
) -> List[StrokePath]:
    """Generate wide translucent yellow marker stroke with wobble and rounded ends.

    - Left-to-right sweep.
    - Uneven top and bottom edges using smooth low-frequency noise (~+-1.5 px).
    - Rounded ends.
    - Extends ~6 px beyond each side of target bbox.
    """
    rng = get_rng(seed)
    x1, y1, x2, y2 = [float(v) for v in bbox]

    x_start = x1 - 6.0
    x_end = x2 + 6.0
    box_height = max(16.0, y2 - y1)
    y_mid = (y1 + y2) / 2.0

    phase = rng.uniform(0.0, 2.0 * math.pi)
    freq = rng.uniform(0.02, 0.04)
    amp = rng.uniform(1.0, 1.8)

    length = max(10.0, x_end - x_start)
    num_samples = max(8, int(length / 10.0))
    raw_points = []
    for i in range(num_samples + 1):
        frac = i / float(num_samples)
        x = x_start + frac * length
        wobble = amp * math.sin(x * freq + phase) + rng.uniform(-0.4, 0.4)
        raw_points.append((x, y_mid + wobble))

    smoothed = chaikin_smooth(raw_points, iterations=1)
    thickness = box_height + 2.0

    return [
        StrokePath(
            points=smoothed,
            thickness=thickness,
            color=color,
            alpha=alpha,
            pen_up_delay=0.0,
            is_highlight=True,
        )
    ]


# ==============================================================================
# 2. UNDERLINE
# ==============================================================================


def generate_underline_strokes(
    bbox: List[float],
    seed: Union[int, str] = 0,
    color: Tuple[int, int, int] = (30, 80, 200),
    thickness: float = 3.0,
    second_pass: bool = False,
) -> List[StrokePath]:
    """Generate hand-drawn underline with tilt and wobble.

    - Slight tilt (+-1.5 degrees).
    - Gentle smooth wobble.
    - Thickness variation between 2.5-3.5 px.
    - Optional second stroke for emphasis.
    """
    rng = get_rng(seed)
    x1, y1, x2, y2 = [float(v) for v in bbox]

    y_base = y2 + 3.5
    x_start = x1 - 2.0
    x_end = x2 + 4.0
    width = max(10.0, x_end - x_start)

    tilt_angle_rad = math.radians(rng.uniform(-1.2, 1.2))
    delta_y = width * math.tan(tilt_angle_rad)

    phase = rng.uniform(0.0, 2.0 * math.pi)
    num_samples = max(6, int(width / 12.0))
    raw_points = []
    for i in range(num_samples + 1):
        frac = i / float(num_samples)
        x = x_start + frac * width
        y = y_base + frac * delta_y + 1.0 * math.sin(frac * math.pi * 2.0 + phase) + rng.uniform(-0.4, 0.4)
        raw_points.append((x, y))

    smoothed = chaikin_smooth(raw_points, iterations=1)
    actual_thickness = max(2.2, min(3.8, thickness + rng.uniform(-0.4, 0.4)))

    strokes = [
        StrokePath(
            points=smoothed,
            thickness=actual_thickness,
            color=color,
            alpha=1.0,
            pen_up_delay=0.0,
        )
    ]

    if second_pass or rng.random() < 0.25:
        p2_start = x_start + width * rng.uniform(0.12, 0.25)
        p2_end = x_end - width * rng.uniform(0.06, 0.15)
        p2_w = p2_end - p2_start
        p2_samples = max(4, int(p2_w / 15.0))
        p2_points = []
        for i in range(p2_samples + 1):
            frac = i / float(p2_samples)
            x = p2_start + frac * p2_w
            y = y_base + 3.0 + frac * delta_y + rng.uniform(-0.5, 0.5)
            p2_points.append((x, y))
        smoothed_p2 = chaikin_smooth(p2_points, iterations=1)
        strokes.append(
            StrokePath(
                points=smoothed_p2,
                thickness=actual_thickness * 0.85,
                color=color,
                alpha=0.9,
                pen_up_delay=rng.uniform(0.05, 0.08),
            )
        )

    return strokes


# ==============================================================================
# 3. CIRCLE
# ==============================================================================


def generate_circle_strokes(
    bbox: List[float],
    seed: Union[int, str] = 0,
    color: Tuple[int, int, int] = (200, 40, 40),
    thickness: float = 3.0,
) -> List[StrokePath]:
    """Generate hand-drawn circle/ellipse around bbox.

    - Includes padding around target.
    - Begins at deterministic pseudo-random angle.
    - Continues ~15% beyond a full revolution (2.3 * pi) so endpoints cross cleanly.
    - Gentle low-frequency radius jitter.
    """
    rng = get_rng(seed)
    x1, y1, x2, y2 = [float(v) for v in bbox]

    pad_x = rng.uniform(9.0, 14.0)
    pad_y = rng.uniform(7.0, 11.0)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    rx = (x2 - x1) / 2.0 + pad_x
    ry = (y2 - y1) / 2.0 + pad_y

    start_angle = rng.uniform(0.0, 2.0 * math.pi)
    total_angle = 2.0 * math.pi * 1.15  # 15% overlap
    num_steps = 36

    raw_points = []
    j_phase1 = rng.uniform(0, 2 * math.pi)
    j_phase2 = rng.uniform(0, 2 * math.pi)

    for i in range(num_steps + 1):
        angle = start_angle + (i / float(num_steps)) * total_angle
        dr = 1.8 * math.sin(angle * 2.0 + j_phase1) + 0.8 * math.cos(angle * 3.0 + j_phase2)
        taper = 0.0
        if i > num_steps * 0.85:
            taper = -rng.uniform(1.2, 2.8)

        x = cx + (rx + dr + taper) * math.cos(angle)
        y = cy + (ry + dr + taper) * math.sin(angle)
        raw_points.append((x, y))

    smoothed = chaikin_smooth(raw_points, iterations=1)
    return [
        StrokePath(
            points=smoothed,
            thickness=thickness,
            color=color,
            alpha=1.0,
            pen_up_delay=0.0,
        )
    ]


# ==============================================================================
# 4. TICK / CHECKMARK
# ==============================================================================


def generate_tick_strokes(
    bbox: List[float],
    seed: Union[int, str] = 0,
    color: Tuple[int, int, int] = (35, 150, 60),
    thickness: float = 3.0,
) -> List[StrokePath]:
    """Generate two separate strokes forming a teacher checkmark.

    - First stroke forms the short descending section.
    - Second stroke forms the longer upward flick.
    """
    rng = get_rng(seed)
    x1, y1, x2, y2 = [float(v) for v in bbox]

    target_h = max(20.0, y2 - y1)
    x_origin = x1 - 24.0 if x1 >= 28.0 else x1 + 4.0
    y_origin = y1 + target_h * 0.45

    len1 = rng.uniform(9.0, 13.0)
    x_vertex = x_origin + len1 * 0.6
    y_vertex = y_origin + len1

    s1_pts = [
        (x_origin, y_origin),
        (
            (x_origin + x_vertex) / 2.0 + rng.uniform(-0.4, 0.4),
            (y_origin + y_vertex) / 2.0 + rng.uniform(-0.4, 0.4),
        ),
        (x_vertex, y_vertex),
    ]

    len2 = rng.uniform(24.0, 30.0)
    x_flick = x_vertex + len2 * 0.65
    y_flick = y_vertex - len2

    s2_pts = [
        (x_vertex, y_vertex),
        (
            x_vertex + (x_flick - x_vertex) * 0.5 + rng.uniform(-0.8, 0.8),
            y_vertex + (y_flick - y_vertex) * 0.5 + rng.uniform(-0.8, 0.8),
        ),
        (x_flick, y_flick),
    ]

    return [
        StrokePath(
            points=chaikin_smooth(s1_pts, iterations=1),
            thickness=thickness + 0.2,  # Firm downstroke
            color=color,
            alpha=1.0,
            pen_up_delay=0.0,
        ),
        StrokePath(
            points=chaikin_smooth(s2_pts, iterations=1),
            thickness=thickness * 0.95,  # Elegant upward flick
            color=color,
            alpha=1.0,
            pen_up_delay=rng.uniform(0.04, 0.08),
        ),
    ]


# ==============================================================================
# 5. ARROW
# ==============================================================================


def generate_arrow_strokes(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    seed: Union[int, str] = 0,
    color: Tuple[int, int, int] = (200, 40, 40),
    thickness: float = 3.0,
) -> List[StrokePath]:
    """Generate curved arrow shaft followed by two short arrowhead wings meeting at the tip.

    - Smooth curved shaft using parabolic deflection.
    - Arrowhead wings start strictly at tip (x2, y2) to meet shaft seamlessly.
    """
    rng = get_rng(seed)
    dx = x2 - x1
    dy = y2 - y1
    dist = math.hypot(dx, dy)
    if dist < 5.0:
        dist = 5.0

    angle = math.atan2(dy, dx)
    perp_x = -math.sin(angle)
    perp_y = math.cos(angle)

    # Gentle natural bow curvature ~4-8px
    curve_amp = rng.choice([-1.0, 1.0]) * min(10.0, max(4.0, dist * 0.08))
    shaft_steps = max(8, int(dist / 10.0))
    shaft_pts = []
    for i in range(shaft_steps + 1):
        frac = i / float(shaft_steps)
        # Smooth bow
        disp = math.sin(frac * math.pi) * curve_amp
        wobble = 0.5 * math.sin(frac * math.pi * 3.0) + rng.uniform(-0.3, 0.3)
        px = x1 + frac * dx + perp_x * (disp + wobble)
        py = y1 + frac * dy + perp_y * (disp + wobble)
        shaft_pts.append((px, py))

    # Guarantee shaft ends precisely at (x2, y2)
    shaft_pts[0] = (x1, y1)
    shaft_pts[-1] = (x2, y2)

    shaft_stroke = StrokePath(
        points=chaikin_smooth(shaft_pts, iterations=1),
        thickness=thickness,
        color=color,
        alpha=1.0,
        pen_up_delay=0.0,
    )

    # Arrowhead wings meeting exactly at (x2, y2)
    head_len = min(16.0, max(11.0, dist * 0.20))
    wing_angle1 = angle + math.pi - math.radians(rng.uniform(24.0, 28.0))
    wing_angle2 = angle + math.pi + math.radians(rng.uniform(24.0, 28.0))

    w1_end = (
        x2 + head_len * math.cos(wing_angle1),
        y2 + head_len * math.sin(wing_angle1),
    )
    w2_end = (
        x2 + head_len * math.cos(wing_angle2),
        y2 + head_len * math.sin(wing_angle2),
    )

    wing1_stroke = StrokePath(
        points=[(x2, y2), w1_end],
        thickness=thickness * 0.95,
        color=color,
        alpha=1.0,
        pen_up_delay=rng.uniform(0.04, 0.07),
    )
    wing2_stroke = StrokePath(
        points=[(x2, y2), w2_end],
        thickness=thickness * 0.95,
        color=color,
        alpha=1.0,
        pen_up_delay=rng.uniform(0.03, 0.06),
    )

    return [shaft_stroke, wing1_stroke, wing2_stroke]


# ==============================================================================
# 6. BOX
# ==============================================================================


def generate_box_strokes(
    bbox: List[float],
    seed: Union[int, str] = 0,
    color: Tuple[int, int, int] = (200, 40, 40),
    thickness: float = 3.0,
    padding: float = 5.0,
) -> List[StrokePath]:
    """Generate 4 hand-drawn rectangle sides with organic waviness and corner overshoots."""
    rng = get_rng(seed)
    x1, y1, x2, y2 = [float(v) for v in bbox]
    x1 -= padding
    y1 -= padding
    x2 += padding
    y2 += padding

    # Corner overshoots ~3-5px
    ov = lambda: rng.uniform(3.0, 5.5)

    def edge_pts(p_start: Tuple[float, float], p_end: Tuple[float, float], axis: str):
        length = math.hypot(p_end[0] - p_start[0], p_end[1] - p_start[1])
        steps = max(5, int(length / 20.0))
        pts = []
        phase = rng.uniform(0, 2 * math.pi)
        for i in range(steps + 1):
            f = i / float(steps)
            x = p_start[0] + f * (p_end[0] - p_start[0])
            y = p_start[1] + f * (p_end[1] - p_start[1])
            # Organic hand waviness perpendicular to line
            wobble = 1.1 * math.sin(f * math.pi * 2.0 + phase) + rng.uniform(-0.3, 0.3)
            if axis == "h":
                y += wobble
            else:
                x += wobble
            pts.append((x, y))
        return pts

    # Top: (x1 - ov, y1) -> (x2 + ov, y1)
    top_pts = edge_pts((x1 - ov(), y1), (x2 + ov(), y1), "h")
    # Right: (x2, y1 - ov) -> (x2, y2 + ov)
    right_pts = edge_pts((x2, y1 - ov()), (x2, y2 + ov()), "v")
    # Bottom: (x2 + ov, y2) -> (x1 - ov, y2)
    bot_pts = edge_pts((x2 + ov(), y2), (x1 - ov(), y2), "h")
    # Left: (x1, y2 + ov) -> (x1, y1 - ov)
    left_pts = edge_pts((x1, y2 + ov()), (x1, y1 - ov()), "v")

    sides = [top_pts, right_pts, bot_pts, left_pts]
    strokes = []
    for i, s_pts in enumerate(sides):
        strokes.append(
            StrokePath(
                points=chaikin_smooth(s_pts, iterations=1),
                thickness=thickness + rng.uniform(-0.25, 0.25),
                color=color,
                alpha=1.0,
                pen_up_delay=0.0 if i == 0 else rng.uniform(0.04, 0.08),
            )
        )
    return strokes


# ==============================================================================
# 7. WRITE — TRUE SINGLE-STROKE HANDWRITING & MATH SYMBOLS
# ==============================================================================


def _find_radicand_span(text: str, radical_idx: int) -> int:
    """Find the character length of the radicand following √."""
    n = len(text)
    idx = radical_idx + 1
    if idx >= n:
        return 0

    first_ch = text[idx]
    if first_ch in ("[", "("):
        matching = "]" if first_ch == "[" else ")"
        depth = 0
        for j in range(idx, n):
            if text[j] == first_ch:
                depth += 1
            elif text[j] == matching:
                depth -= 1
                if depth == 0:
                    return j - idx + 1
        return n - idx
    else:
        j = idx
        while j < n and text[j] not in (" ", "+", "-", "=", "*", "/"):
            j += 1
        return max(1, j - idx)


def generate_write_strokes(
    text: str,
    position: Tuple[float, float],
    font_size: float = 24.0,
    line_height: float = 31.2,
    seed: Union[int, str] = 0,
    color: Tuple[int, int, int] = (25, 25, 25),
    thickness: float = 2.8,
) -> List[StrokePath]:
    """Generate true single-stroke handwriting using Hershey 'futural' font.

    Preserves mathematical symbols:
    - √ (radical): single-stroke check hook and procedural overbar with downward terminal flick.
    - ² (superscript): scaled (58%) and raised standard '2' with clearance.
    - ₁ / ₂ (subscripts): scaled (58%) and lowered standard '1'/'2'.
    - Operators: +, -, =, (, ), [, ], etc. with clean breathing room.

    Adds per-character baseline jitter (+-1.2 px), rotation (+-1.5 deg), size variation (+-3%),
    Chaikin smoothing, and 40-90ms pen-up pauses.
    """
    rng = get_rng(seed)
    hf = get_hershey_font()

    strokes_out: List[StrokePath] = []
    base_x, base_y = position

    scale_norm = font_size / 22.0

    lines = text.split("\n")
    for line_idx, line in enumerate(lines):
        cursor_x = base_x
        baseline_y = base_y + line_idx * line_height + font_size * 0.85

        char_i = 0
        n_chars = len(line)

        while char_i < n_chars:
            ch = line[char_i]

            # Jitter parameters per character
            jit_size = 1.0 + rng.uniform(-0.03, 0.03)
            jit_rot_deg = rng.uniform(-1.5, 1.5)
            jit_rot_rad = math.radians(jit_rot_deg)
            cos_r = math.cos(jit_rot_rad)
            sin_r = math.sin(jit_rot_rad)
            jit_base_y = rng.uniform(-1.2, 1.2)
            jit_base_x = rng.uniform(-0.4, 0.4)

            char_scale = scale_norm * jit_size

            # Extra breathing space around mathematical operators
            if ch in ("=", "+", "-"):
                cursor_x += 3.5 * char_scale

            # -------------------------------------------------------------
            # Special Case: Radical Symbol √
            # -------------------------------------------------------------
            if ch == "√":
                radicand_len = _find_radicand_span(line, char_i)
                approx_radicand_width = max(18.0, radicand_len * 12.8 * scale_norm)

                hook_w = 11.0 * char_scale
                hook_top = baseline_y - 23.0 * char_scale + jit_base_y
                hook_mid = baseline_y - 7.0 * char_scale + jit_base_y
                hook_bot = baseline_y + 3.0 * char_scale + jit_base_y

                # Stroke 1: Authentic radical check hook
                hook_pts = [
                    (cursor_x, hook_mid),
                    (cursor_x + hook_w * 0.25, hook_mid + 2.0 * char_scale),
                    (cursor_x + hook_w * 0.45, hook_bot),
                    (cursor_x + hook_w, hook_top),
                ]
                strokes_out.append(
                    StrokePath(
                        points=chaikin_smooth(hook_pts, iterations=1),
                        thickness=thickness * 1.05,
                        color=color,
                        alpha=1.0,
                        pen_up_delay=rng.uniform(0.04, 0.08),
                    )
                )

                # Stroke 2: Horizontal overbar with subtle terminal flick
                overbar_x_start = cursor_x + hook_w
                overbar_x_end = overbar_x_start + approx_radicand_width + 4.0
                bar_samples = max(4, int((overbar_x_end - overbar_x_start) / 16.0))
                bar_pts = []
                for s in range(bar_samples + 1):
                    f = s / float(bar_samples)
                    bx = overbar_x_start + f * (overbar_x_end - overbar_x_start)
                    by = hook_top + rng.uniform(-0.5, 0.5)
                    bar_pts.append((bx, by))
                # Terminal downward flick
                bar_pts.append((overbar_x_end + 2.0 * char_scale, hook_top + 4.0 * char_scale))

                strokes_out.append(
                    StrokePath(
                        points=chaikin_smooth(bar_pts, iterations=1),
                        thickness=thickness * 0.92,
                        color=color,
                        alpha=1.0,
                        pen_up_delay=rng.uniform(0.03, 0.06),
                    )
                )

                cursor_x += hook_w + 3.0 * char_scale
                char_i += 1
                continue

            # -------------------------------------------------------------
            # Special Case: Superscript '²'
            # -------------------------------------------------------------
            if ch == "²":
                sub_scale = char_scale * 0.56
                y_shift = -12.5 * char_scale
                g_list = list(hf.glyphs_for_text("2"))
                if g_list:
                    g = g_list[0]
                    c_center_x = cursor_x + (g.char_width / 2.0) * sub_scale
                    c_center_y = baseline_y + y_shift + jit_base_y
                    for s in g.strokes:
                        s_pts = []
                        for px, py in s:
                            lx = px * sub_scale
                            ly = (py - 9.0) * sub_scale
                            rx = lx * cos_r - ly * sin_r + c_center_x + jit_base_x
                            ry = lx * sin_r + ly * cos_r + c_center_y
                            s_pts.append((rx, ry))
                        if s_pts:
                            strokes_out.append(
                                StrokePath(
                                    points=chaikin_smooth(s_pts, iterations=1),
                                    thickness=max(1.8, thickness * 0.78),
                                    color=color,
                                    alpha=1.0,
                                    pen_up_delay=rng.uniform(0.04, 0.08),
                                )
                            )
                    cursor_x += g.char_width * sub_scale + 3.0 * char_scale
                char_i += 1
                continue

            # -------------------------------------------------------------
            # Special Case: Subscripts '₁', '₂', '₃', '₄'
            # -------------------------------------------------------------
            if ch in ("₁", "₂", "₃", "₄"):
                digit_map = {"₁": "1", "₂": "2", "₃": "3", "₄": "4"}
                base_digit = digit_map[ch]
                sub_scale = char_scale * 0.56
                y_shift = 5.5 * char_scale
                g_list = list(hf.glyphs_for_text(base_digit))
                if g_list:
                    g = g_list[0]
                    c_center_x = cursor_x + (g.char_width / 2.0) * sub_scale
                    c_center_y = baseline_y + y_shift + jit_base_y
                    for s in g.strokes:
                        s_pts = []
                        for px, py in s:
                            lx = px * sub_scale
                            ly = (py - 9.0) * sub_scale
                            rx = lx * cos_r - ly * sin_r + c_center_x + jit_base_x
                            ry = lx * sin_r + ly * cos_r + c_center_y
                            s_pts.append((rx, ry))
                        if s_pts:
                            strokes_out.append(
                                StrokePath(
                                    points=chaikin_smooth(s_pts, iterations=1),
                                    thickness=max(1.8, thickness * 0.78),
                                    color=color,
                                    alpha=1.0,
                                    pen_up_delay=rng.uniform(0.04, 0.08),
                                )
                            )
                    cursor_x += g.char_width * sub_scale + 3.0 * char_scale
                char_i += 1
                continue

            # -------------------------------------------------------------
            # Standard ASCII Glyph via Hershey futural
            # -------------------------------------------------------------
            g_list = list(hf.glyphs_for_text(ch))
            if not g_list:
                # Space or unknown char: advance
                cursor_x += 14.0 * char_scale
                char_i += 1
                continue

            g = g_list[0]
            # Height multiplier for brackets to enclose exponents comfortably
            h_stretch = 1.15 if ch in ("[", "]", "(", ")") else 1.0

            c_center_x = cursor_x + (g.char_width / 2.0) * char_scale
            c_center_y = baseline_y + jit_base_y

            char_strokes = list(g.strokes)
            for s_idx, s in enumerate(char_strokes):
                if not s:
                    continue
                s_pts = []
                for px, py in s:
                    lx = px * char_scale
                    ly = (py - 9.0) * char_scale * h_stretch
                    rx = lx * cos_r - ly * sin_r + c_center_x + jit_base_x
                    ry = lx * sin_r + ly * cos_r + c_center_y
                    s_pts.append((rx, ry))

                smoothed_pts = chaikin_smooth(s_pts, iterations=1)
                # Subtle thickness differentiation: downstrokes slightly firmer
                p0 = smoothed_pts[0]
                p1 = smoothed_pts[-1]
                is_downstroke = (p1[1] - p0[1]) > abs(p1[0] - p0[0])
                stroke_th = thickness * 1.06 if is_downstroke else thickness * 0.95

                strokes_out.append(
                    StrokePath(
                        points=smoothed_pts,
                        thickness=stroke_th,
                        color=color,
                        alpha=1.0,
                        pen_up_delay=rng.uniform(0.04, 0.09) if s_idx == 0 else rng.uniform(0.03, 0.06),
                    )
                )

            cursor_x += g.char_width * char_scale
            if ch in ("=", "+", "-"):
                cursor_x += 3.5 * char_scale

            char_i += 1

    return strokes_out


# ==============================================================================
# 8. DRAW — ROUGH.JS STYLE DIAGRAM PRIMITIVES
# ==============================================================================


def _sketch_line(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    rng: random.Random,
    color: Tuple[int, int, int],
    thickness: float,
    is_dashed: bool = False,
) -> List[StrokePath]:
    """Rough.js-style sketchy line supporting continuous and dashed styles."""
    dx = x2 - x1
    dy = y2 - y1
    dist = math.hypot(dx, dy)
    if dist < 2.0:
        return []

    angle = math.atan2(dy, dx)
    perp_x = -math.sin(angle)
    perp_y = math.cos(angle)

    if is_dashed:
        # Single clean sketchy trajectory marked as dashed for Cairo native dash pattern
        curve_amp = rng.uniform(-0.8, 0.8)
        num_pts = max(4, int(dist / 20.0))
        pts = []
        for i in range(num_pts + 1):
            f = i / float(num_pts)
            disp = math.sin(f * math.pi) * curve_amp
            px = x1 + f * dx + perp_x * disp
            py = y1 + f * dy + perp_y * disp
            pts.append((px, py))
        pts[0] = (x1, y1)
        pts[-1] = (x2, y2)

        return [
            StrokePath(
                points=chaikin_smooth(pts, iterations=1),
                thickness=thickness * 0.95,
                color=color,
                alpha=1.0,
                pen_up_delay=0.04,
                is_dashed=True,
            )
        ]

    # Continuous line: 2 passes with slight offsets
    strokes = []
    for pass_idx in range(2):
        jit1 = rng.uniform(-0.8, 0.8)
        jit2 = rng.uniform(-0.8, 0.8)
        curve_amp = rng.uniform(-1.0, 1.0)
        num_pts = max(4, int(dist / 20.0))
        pts = []
        for i in range(num_pts + 1):
            f = i / float(num_pts)
            disp = math.sin(f * math.pi) * curve_amp
            px = x1 + f * dx + perp_x * disp + rng.uniform(-0.3, 0.3)
            py = y1 + f * dy + perp_y * disp + rng.uniform(-0.3, 0.3)
            pts.append((px, py))
        pts[0] = (x1 + perp_x * jit1, y1 + perp_y * jit1)
        pts[-1] = (x2 + perp_x * jit2, y2 + perp_y * jit2)

        strokes.append(
            StrokePath(
                points=chaikin_smooth(pts, iterations=1),
                thickness=thickness + rng.uniform(-0.25, 0.25),
                color=color,
                alpha=0.9 if pass_idx == 1 else 1.0,
                pen_up_delay=0.0 if pass_idx == 0 else rng.uniform(0.03, 0.06),
            )
        )
    return strokes


def generate_draw_strokes(
    primitives: List[Dict[str, Any]],
    zone_bbox: List[float],
    seed: Union[int, str] = 0,
    color: Tuple[int, int, int] = (25, 25, 25),
    thickness: float = 2.8,
) -> List[StrokePath]:
    """Generate rough.js sketchy stroke paths for diagram primitives in local [0, 100] coords.

    Supported primitives:
    - axis: coordinate axes with arrowheads
    - point: point marker dot
    - line: straight or dashed line
    - polygon: closed polygon
    - circle: rough sketched circle
    - label: handwritten text label
    """
    rng = get_rng(seed)
    zx1, zy1, zx2, zy2 = [float(v) for v in zone_bbox]
    zw = zx2 - zx1
    zh = zy2 - zy1

    def to_pix(x_norm: float, y_norm: float) -> Tuple[float, float]:
        return (zx1 + (x_norm / 100.0) * zw, zy1 + (y_norm / 100.0) * zh)

    strokes_out: List[StrokePath] = []

    for prim in primitives:
        ptype = prim.get("type")

        # -------------------------------------------------------------
        # Axis
        # -------------------------------------------------------------
        if ptype == "axis":
            x1, y1 = to_pix(float(prim.get("x1", 0.0)), float(prim.get("y1", 0.0)))
            x2, y2 = to_pix(float(prim.get("x2", 100.0)), float(prim.get("y2", 100.0)))
            strokes_out.extend(
                _sketch_line(x1, y1, x2, y2, rng, color, thickness, is_dashed=False)
            )
            # Arrowhead at end
            arr = generate_arrow_strokes(
                x2 - (x2 - x1) * 0.1,
                y2 - (y2 - y1) * 0.1,
                x2,
                y2,
                seed=rng.randint(0, 10000),
                color=color,
                thickness=thickness,
            )
            strokes_out.extend(arr[1:])

        # -------------------------------------------------------------
        # Line
        # -------------------------------------------------------------
        elif ptype == "line":
            x1, y1 = to_pix(float(prim.get("x1", 0.0)), float(prim.get("y1", 0.0)))
            x2, y2 = to_pix(float(prim.get("x2", 100.0)), float(prim.get("y2", 100.0)))
            is_dashed = bool(prim.get("dashed") or prim.get("style", {}).get("dashed"))
            strokes_out.extend(
                _sketch_line(x1, y1, x2, y2, rng, color, thickness, is_dashed=is_dashed)
            )

        # -------------------------------------------------------------
        # Point
        # -------------------------------------------------------------
        elif ptype == "point":
            px, py = to_pix(float(prim.get("x", 0.0)), float(prim.get("y", 0.0)))
            # Neat circular point marker dot (radius ~3.5px)
            dot_r = 3.5
            dot_pts = []
            for a in range(12):
                ang = (a / 12.0) * 2.0 * math.pi
                dot_pts.append((px + dot_r * math.cos(ang), py + dot_r * math.sin(ang)))
            dot_pts.append(dot_pts[0])
            strokes_out.append(
                StrokePath(
                    points=dot_pts,
                    thickness=thickness + 0.6,
                    color=color,
                    alpha=1.0,
                    pen_up_delay=rng.uniform(0.04, 0.08),
                )
            )
            # If text is provided in point primitive, separate cleanly
            if prim.get("text"):
                lbl_pos = (px + 10.0, py - 8.0)
                strokes_out.extend(
                    generate_write_strokes(
                        prim["text"],
                        lbl_pos,
                        font_size=18.0,
                        seed=rng.randint(0, 10000),
                        color=color,
                        thickness=thickness * 0.9,
                    )
                )

        # -------------------------------------------------------------
        # Polygon
        # -------------------------------------------------------------
        elif ptype == "polygon":
            raw_pts = prim.get("points", [])
            if len(raw_pts) >= 3:
                pix_pts = [to_pix(p[0], p[1]) for p in raw_pts]
                pix_pts.append(pix_pts[0])
                for i in range(len(pix_pts) - 1):
                    p1 = pix_pts[i]
                    p2 = pix_pts[i + 1]
                    strokes_out.extend(
                        _sketch_line(p1[0], p1[1], p2[0], p2[1], rng, color, thickness)
                    )

        # -------------------------------------------------------------
        # Circle
        # -------------------------------------------------------------
        elif ptype == "circle":
            cx, cy = to_pix(float(prim.get("cx", 50.0)), float(prim.get("cy", 50.0)))
            r = (float(prim.get("r", 10.0)) / 100.0) * zw
            c_box = [cx - r, cy - r, cx + r, cy + r]
            strokes_out.extend(
                generate_circle_strokes(
                    c_box, seed=rng.randint(0, 10000), color=color, thickness=thickness
                )
            )

        # -------------------------------------------------------------
        # Label
        # -------------------------------------------------------------
        elif ptype == "label":
            lx, ly = to_pix(float(prim.get("x", 0.0)), float(prim.get("y", 0.0)))
            label_text = prim.get("text", "")
            if label_text:
                strokes_out.extend(
                    generate_write_strokes(
                        label_text,
                        (lx, ly),
                        font_size=19.0,
                        seed=rng.randint(0, 10000),
                        color=color,
                        thickness=thickness * 0.92,
                    )
                )

    return strokes_out


# ==============================================================================
# DISPATCHER
# ==============================================================================


def generate_event_strokes(event: Dict[str, Any]) -> List[StrokePath]:
    """Generate stroke paths for any resolved annotation event.

    Dispatches based on event['type'] and uses event['id'] for deterministic seeding.
    """
    etype = event.get("type")
    eid = event.get("id", "evt_default")
    color = parse_hex_color(event.get("color"), default=(25, 25, 25))
    thickness = float(event.get("params", {}).get("stroke_width", 2.8))

    if etype == "highlight":
        bbox = event.get("resolved_bbox") or event.get("bbox")
        h_color = parse_hex_color(event.get("color"), default=(255, 229, 0))
        alpha = float(event.get("params", {}).get("alpha", 0.35))
        return generate_highlight_strokes(bbox, seed=eid, color=h_color, alpha=alpha)

    elif etype == "underline":
        bbox = event.get("resolved_bbox") or event.get("bbox")
        u_color = parse_hex_color(event.get("color"), default=(30, 80, 200))
        return generate_underline_strokes(bbox, seed=eid, color=u_color, thickness=thickness)

    elif etype == "circle":
        bbox = event.get("resolved_bbox") or event.get("bbox")
        c_color = parse_hex_color(event.get("color"), default=(200, 40, 40))
        return generate_circle_strokes(bbox, seed=eid, color=c_color, thickness=thickness)

    elif etype == "box":
        bbox = event.get("resolved_bbox") or event.get("bbox")
        b_color = parse_hex_color(event.get("color"), default=(200, 40, 40))
        return generate_box_strokes(bbox, seed=eid, color=b_color, thickness=thickness)

    elif etype == "tick":
        bbox = event.get("resolved_bbox") or event.get("bbox")
        t_color = parse_hex_color(event.get("color"), default=(35, 150, 60))
        return generate_tick_strokes(bbox, seed=eid, color=t_color, thickness=thickness)

    elif etype == "arrow":
        bbox = event.get("resolved_bbox") or event.get("bbox")
        a_color = parse_hex_color(event.get("color"), default=(200, 40, 40))
        x1, y1, x2, y2 = bbox
        if "start" in event and "end" in event:
            p1 = event["start"]
            p2 = event["end"]
            x1, y1, x2, y2 = p1[0], p1[1], p2[0], p2[1]
        return generate_arrow_strokes(x1, y1, x2, y2, seed=eid, color=a_color, thickness=thickness)

    elif etype == "write":
        text = event.get("text", "")
        pos = event.get("resolved_position") or [event.get("resolved_bbox", [0, 0])[0], event.get("resolved_bbox", [0, 0])[1]]
        font_size = float(event.get("font_size", 24.0))
        line_height = float(event.get("line_height", font_size * 1.3))
        w_color = parse_hex_color(event.get("color"), default=(25, 25, 25))
        return generate_write_strokes(
            text,
            (float(pos[0]), float(pos[1])),
            font_size=font_size,
            line_height=line_height,
            seed=eid,
            color=w_color,
            thickness=thickness,
        )

    elif etype == "draw":
        prims = event.get("primitives", [])
        zone_bbox = event.get("resolved_zone_bbox") or event.get("resolved_bbox") or [0, 0, 100, 100]
        d_color = parse_hex_color(event.get("color"), default=(25, 25, 25))
        return generate_draw_strokes(prims, zone_bbox, seed=eid, color=d_color, thickness=thickness)

    return []
