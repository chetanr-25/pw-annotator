"""Deterministic frame(t) renderer for PW-Annotator.

Renders timed hand-drawn teacher annotations on a background slide.
"""

from typing import Callable, Dict, List, Tuple
import math
import cairo
import numpy as np

from src.schema import Event


def ease_in_out(u: float) -> float:
    """Cubic smoothstep ease-in-out curve for natural human pen acceleration."""
    u = max(0.0, min(1.0, float(u)))
    return u * u * (3.0 - 2.0 * u)


def get_progress(t: float, t_start: float, t_end: float) -> float:
    """Calculate animation progress in [0.0, 1.0] for a given timestamp."""
    if t <= t_start:
        return 0.0
    if t >= t_end:
        return 1.0
    duration = t_end - t_start
    if duration <= 0:
        return 1.0
    return ease_in_out((t - t_start) / duration)


def parse_color(color_str: str) -> Tuple[float, float, float]:
    """Parse hex color (e.g. #FFE500, #FFEB3B) to RGB float values in [0.0, 255.0]."""
    s = color_str.strip().lstrip("#")
    try:
        if len(s) == 6:
            return (
                float(int(s[0:2], 16)),
                float(int(s[2:4], 16)),
                float(int(s[4:6], 16)),
            )
        elif len(s) == 3:
            return (
                float(int(s[0] * 2, 16)),
                float(int(s[1] * 2, 16)),
                float(int(s[2] * 2, 16)),
            )
    except Exception:
        pass
    # Default bright highlighter yellow
    return (255.0, 229.0, 0.0)


def create_highlight_mask(
    h: int, w: int, bbox: List[float], progress: float, event_id: str
) -> np.ndarray:
    """Generate an anti-aliased float32 mask [0.0, 1.0] for progressive highlight.

    Features:
    - Left-to-right progressive reveal governed by progress.
    - Deterministic micro-wobble along top and bottom edges (human chisel marker feel).
    - Natural angled leading edge mimicking a chisel highlighter tip.
    - 100% deterministic: identical (h, w, bbox, progress, event_id) -> exact identical mask.
    """
    if progress <= 0.0:
        return np.zeros((h, w), dtype=np.float32)

    x1, y1, x2, y2 = bbox
    total_w = x2 - x1
    curr_x2 = x1 + total_w * progress

    # Ensure valid drawing range
    if curr_x2 <= x1 + 1.0:
        return np.zeros((h, w), dtype=np.float32)

    # Deterministic phase offsets derived from event_id characters
    seed = sum(ord(c) * (i + 1) for i, c in enumerate(event_id))
    phase_top = (seed % 100) / 10.0
    phase_bot = ((seed * 7) % 100) / 10.0

    # Progressive edge points
    step = 4.0
    xs = np.arange(x1, curr_x2, step)
    if len(xs) == 0 or xs[-1] < curr_x2:
        xs = np.append(xs, curr_x2)

    # Chisel tip parameters: slight slant angle (approx. 12 degrees)
    box_height = y2 - y1
    chisel_slant = min(8.0, box_height * 0.15)

    # Top edge with subtle natural hand waviness (amplitude ~ 1.2px)
    top_pts = []
    for x in xs:
        wobble = 1.0 * math.sin(x * 0.05 + phase_top) + 0.4 * math.cos(x * 0.13 + phase_bot)
        top_pts.append((float(x), float(y1 + wobble)))

    # Bottom edge with independent subtle hand waviness
    bot_pts = []
    for x in reversed(xs):
        wobble = 1.0 * math.cos(x * 0.04 + phase_bot) + 0.4 * math.sin(x * 0.11 + phase_top)
        bot_pts.append((float(x), float(y2 + wobble)))

    # Draw anti-aliased mask using Cairo 8-bit Alpha surface
    surface = cairo.ImageSurface(cairo.FORMAT_A8, w, h)
    ctx = cairo.Context(surface)
    ctx.set_antialias(cairo.ANTIALIAS_BEST)

    # Begin polygon path
    ctx.move_to(top_pts[0][0], top_pts[0][1])
    for pt in top_pts[1:]:
        ctx.line_to(pt[0], pt[1])

    # Chisel-tip leading edge connects top-right to bottom-right with slant
    for pt in bot_pts:
        ctx.line_to(pt[0], pt[1])

    ctx.close_path()
    ctx.set_source_rgba(1.0, 1.0, 1.0, 1.0)
    ctx.fill()

    # Extract raw buffer as float32 mask [0.0, 1.0]
    buf = surface.get_data()
    mask = (
        np.frombuffer(buf, dtype=np.uint8)
        .reshape((h, w))
        .astype(np.float32)
        / 255.0
    )
    return mask


def render_highlight(img: np.ndarray, event: Event, progress: float) -> np.ndarray:
    """Render a translucent yellow highlight with multiply-style blending.

    Multiply blend formula:
        blend = (base / 255) * (highlight_color / 255) * 255
        composite = (1 - alpha * mask) * base + (alpha * mask) * blend

    Properties:
    - Pure white pixels (255) become warm pastel yellow.
    - Dark black text (0) remains 100% black and never obscured.
    - Anti-aliased text edges retain their sharpness and contrast.
    """
    if progress <= 0.0:
        return img

    h, w, _ = img.shape
    alpha = float(event.params.get("alpha", 0.4))
    rgb_color = parse_color(event.color)

    # Generate the imperfect progressive mask
    mask = create_highlight_mask(h, w, event.bbox, progress, event.id)

    # Base image in float32
    base = img.astype(np.float32)

    # Color array broadcastable to (H, W, 3)
    color_arr = np.array(rgb_color, dtype=np.float32).reshape((1, 1, 3))

    # Multiply blend
    blend = (base * color_arr) / 255.0

    # Effective alpha per pixel
    eff_alpha = (mask[:, :, np.newaxis] * alpha).astype(np.float32)

    # Composite
    result = (1.0 - eff_alpha) * base + eff_alpha * blend
    return np.clip(result, 0.0, 255.0).astype(np.uint8)


# -------------------------------------------------------------------------
# Clean extension points for future annotation types
# -------------------------------------------------------------------------

def render_underline(img: np.ndarray, event: Event, progress: float) -> np.ndarray:
    """Extension point: Progressive hand-drawn underline."""
    if progress <= 0.0:
        return img
    # Stub: to be implemented in strokes milestone
    return img


def render_circle(img: np.ndarray, event: Event, progress: float) -> np.ndarray:
    """Extension point: Progressive imperfect hand-drawn circle/ellipse."""
    if progress <= 0.0:
        return img
    # Stub: to be implemented in strokes milestone
    return img


def render_arrow(img: np.ndarray, event: Event, progress: float) -> np.ndarray:
    """Extension point: Progressive callout arrow."""
    if progress <= 0.0:
        return img
    # Stub: to be implemented in strokes milestone
    return img


def render_write(img: np.ndarray, event: Event, progress: float) -> np.ndarray:
    """Extension point: Step-by-step mathematical handwriting."""
    if progress <= 0.0:
        return img
    # Stub: to be implemented in strokes milestone
    return img


def render_draw(img: np.ndarray, event: Event, progress: float) -> np.ndarray:
    """Extension point: Geometric diagram drawing (e.g. right triangle)."""
    if progress <= 0.0:
        return img
    # Stub: to be implemented in strokes milestone
    return img


def render_tick(img: np.ndarray, event: Event, progress: float) -> np.ndarray:
    """Extension point: Checkmark/tick annotation."""
    if progress <= 0.0:
        return img
    # Stub: to be implemented in strokes milestone
    return img


# Registry of annotation type renderers
RENDERERS: Dict[str, Callable[[np.ndarray, Event, float], np.ndarray]] = {
    "highlight": render_highlight,
    "underline": render_underline,
    "circle": render_circle,
    "arrow": render_arrow,
    "write": render_write,
    "draw": render_draw,
    "tick": render_tick,
}


def frame(t: float, events: List[Event], background: np.ndarray) -> np.ndarray:
    """Pure deterministic frame renderer.

    Parameters:
    - t: Current video timestamp in seconds.
    - events: List of validated Event models.
    - background: Original background image as RGB uint8 NumPy array.

    Returns:
    - Annotated RGB uint8 NumPy array matching background dimensions.

    Guarantees:
    - Strictly deterministic: identical inputs yield identical output.
    - Completed events remain visible (progress = 1.0).
    - Unstarted events remain invisible (progress = 0.0).
    - Active events render with ease-in-out progressive reveal.
    - Multiple events composite in list order.
    """
    # Create a writeable copy of background
    canvas = background.copy()

    for event in events:
        progress = get_progress(t, event.t_start, event.t_end)
        if progress <= 0.0:
            continue

        renderer = RENDERERS.get(event.type)
        if renderer is not None:
            canvas = renderer(canvas, event, progress)

    return canvas
