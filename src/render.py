"""Deterministic frame(t) renderer for PW-Annotator.

Renders timed hand-drawn teacher annotations on a background slide using
humanized stroke vectors, 2x supersampling anti-aliasing, transparent layer compositing,
multiply blending for highlights, and a dynamic pen-tip indicator.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import math
import cairo
import cv2
import numpy as np

from src.schema import Event
from src.strokes import (
    StrokePath,
    generate_event_strokes,
    parse_hex_color,
)


def ease_in_out(u: float) -> float:
    """Cubic smoothstep ease-in-out curve for natural human pen acceleration."""
    u = max(0.0, min(1.0, float(u)))
    return u * u * (3.0 - 2.0 * u)


def get_progress(t: float, t_start: float, t_end: float) -> float:
    """Calculate normalized animation progress in [0.0, 1.0] for a given timestamp."""
    if t <= t_start:
        return 0.0
    if t >= t_end:
        return 1.0
    duration = t_end - t_start
    if duration <= 0.0:
        return 1.0
    return ease_in_out((t - t_start) / duration)


def parse_color(color_str: str) -> Tuple[float, float, float]:
    """Parse color string to RGB float values in [0.0, 255.0] (legacy compatibility)."""
    c = parse_hex_color(color_str, default=(255, 229, 0))
    return (float(c[0]), float(c[1]), float(c[2]))


def _get_partial_stroke_points(
    points: List[Tuple[float, float]], revealed_len: float
) -> Tuple[List[Tuple[float, float]], Tuple[float, float]]:
    """Return the partial polyline points up to revealed euclidean length, and the active tip point."""
    if len(points) <= 1 or revealed_len <= 0.0:
        pt = points[0] if points else (0.0, 0.0)
        return ([pt], pt)

    accum = 0.0
    partial = [points[0]]
    for i in range(len(points) - 1):
        p0 = points[i]
        p1 = points[i + 1]
        seg_len = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        if seg_len < 1e-6:
            continue
        if accum + seg_len >= revealed_len:
            frac = max(0.0, min(1.0, (revealed_len - accum) / seg_len))
            interp = (p0[0] + frac * (p1[0] - p0[0]), p0[1] + frac * (p1[1] - p0[1]))
            partial.append(interp)
            return (partial, interp)
        accum += seg_len
        partial.append(p1)

    return (partial, points[-1])


class EventStrokesTimeline:
    """Precomputed stroke geometry and progressive timing for an annotation event."""

    def __init__(self, event_dict: Dict[str, Any]):
        self.event_id = event_dict.get("id", "evt_default")
        self.t_start = float(event_dict.get("t_start", 0.0))
        self.t_end = float(event_dict.get("t_end", self.t_start + 1.0))
        self.duration = max(0.01, self.t_end - self.t_start)

        # Generate stroke paths
        self.strokes: List[StrokePath] = generate_event_strokes(event_dict)

        # Precompute stroke lengths and pen-up delays
        self.lengths: List[float] = [max(1.0, s.length()) for s in self.strokes]
        self.total_length = max(1.0, sum(self.lengths))

        raw_pen_ups = [s.pen_up_delay for s in self.strokes]
        if raw_pen_ups:
            raw_pen_ups[0] = 0.0  # First stroke doesn't have pen-up pause before start

        total_raw_pen_up = sum(raw_pen_ups)
        # Cap pen-up delays at 35% of event duration so drawing time is prioritized
        if total_raw_pen_up > 0.35 * self.duration:
            scale_factor = (0.35 * self.duration) / total_raw_pen_up
            self.pen_ups = [p * scale_factor for p in raw_pen_ups]
        else:
            self.pen_ups = raw_pen_ups

        total_pen_up_time = sum(self.pen_ups)
        draw_budget = max(0.01, self.duration - total_pen_up_time)

        # Schedule stroke time windows: [t_draw_start, t_draw_end] and [t_pause_start, t_pause_end]
        self.windows: List[Tuple[float, float, float, float]] = []
        # (pause_start, pause_end, draw_start, draw_end)

        curr_t = self.t_start
        for i, s_len in enumerate(self.lengths):
            p_delay = self.pen_ups[i]
            p_start = curr_t
            p_end = curr_t + p_delay
            draw_time = draw_budget * (s_len / self.total_length)
            d_start = p_end
            d_end = d_start + draw_time
            self.windows.append((p_start, p_end, d_start, d_end))
            curr_t = d_end

    def get_render_state(
        self, t: float
    ) -> Tuple[List[Tuple[StrokePath, List[Tuple[float, float]]]], Optional[Tuple[float, float, Tuple[int, int, int]]]]:
        """Evaluate stroke progress at timestamp t.

        Returns:
            - List of (stroke, partial_points) for all visible strokes.
            - Active pen tip: (tip_x, tip_y, color) or None if idle or in pen-up pause.
        """
        # Event has not started
        if t <= self.t_start:
            return ([], None)

        # Event is completely finished
        if t >= self.t_end:
            finished = [(s, s.points) for s in self.strokes if s.points]
            return (finished, None)

        visible_strokes: List[Tuple[StrokePath, List[Tuple[float, float]]]] = []
        active_tip: Optional[Tuple[float, float, Tuple[int, int, int]]] = None

        for i, stroke in enumerate(self.strokes):
            if not stroke.points:
                continue

            p_start, p_end, d_start, d_end = self.windows[i]

            if t < p_start:
                # Future stroke not yet reached
                break

            elif t < d_start:
                # Currently in pen-up pause before this stroke!
                # Pen cursor is lifted (None), stroke not drawn yet.
                break

            elif t < d_end:
                # Currently drawing this stroke!
                dur = max(0.001, d_end - d_start)
                norm_u = (t - d_start) / dur
                if norm_u >= 0.985:
                    # Pen lifts at stroke completion, avoiding lingering dot
                    visible_strokes.append((stroke, stroke.points))
                    active_tip = None
                else:
                    frac = ease_in_out(norm_u)
                    revealed_d = frac * self.lengths[i]
                    p_pts, tip = _get_partial_stroke_points(stroke.points, revealed_d)
                    visible_strokes.append((stroke, p_pts))
                    active_tip = (tip[0], tip[1], stroke.color)
                break

            else:
                # Fully drawn stroke
                visible_strokes.append((stroke, stroke.points))

        return (visible_strokes, active_tip)


def _draw_pen_indicator(
    ctx: cairo.Context, tip_x: float, tip_y: float, color: Tuple[int, int, int]
) -> None:
    """Draw a refined digital stylus tip indicator at the active pen point."""
    r = color[0] / 255.0
    g = color[1] / 255.0
    b = color[2] / 255.0

    # Soft outer glow ring
    ctx.set_source_rgba(r, g, b, 0.22)
    ctx.arc(tip_x, tip_y, 6.0, 0, 2 * math.pi)
    ctx.fill()

    # Stylus tip bead
    ctx.set_source_rgba(max(0.0, r * 0.7), max(0.0, g * 0.7), max(0.0, b * 0.7), 0.95)
    ctx.arc(tip_x, tip_y, 3.5, 0, 2 * math.pi)
    ctx.fill()

    # Specular glint
    ctx.set_source_rgba(1.0, 1.0, 1.0, 0.9)
    ctx.arc(tip_x - 1.0, tip_y - 1.0, 1.2, 0, 2 * math.pi)
    ctx.fill()


def get_pen_cursor_at(
    t: float, events: List[Union[Event, Dict[str, Any]]]
) -> Optional[Dict[str, Any]]:
    """Inspect active pen cursor state at timestamp t across all events.

    Returns:
        dict with 'position', 'color', 'is_drawing' if a stroke is actively drawing,
        or None if idle.
    """
    for evt in events:
        evt_dict = evt.model_dump() if isinstance(evt, Event) else dict(evt)
        # Un-normalize [0, 1] coordinates if present
        box = evt_dict.get("bbox") or evt_dict.get("resolved_bbox")
        if box and len(box) == 4 and all(0.0 <= float(v) <= 1.0 for v in box) and (box[2] > box[0] or box[3] > box[1]):
            evt_dict["bbox"] = [
                round(float(box[0]) * w, 1),
                round(float(box[1]) * h, 1),
                round(float(box[2]) * w, 1),
                round(float(box[3]) * h, 1),
            ]
            evt_dict["resolved_bbox"] = list(evt_dict["bbox"])

        t_start = float(evt_dict.get("t_start", 0.0))
        t_end = float(evt_dict.get("t_end", 0.0))
        if t_start < t < t_end:
            timeline = EventStrokesTimeline(evt_dict)
            _, active_tip = timeline.get_render_state(t)
            if active_tip is not None:
                return {
                    "position": (active_tip[0], active_tip[1]),
                    "color": active_tip[2],
                    "is_drawing": True,
                }
    return None


def frame(
    t: float,
    events: List[Union[Event, Dict[str, Any]]],
    background: np.ndarray,
    return_pen_state: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Optional[Dict[str, Any]]]]:
    """Pure deterministic frame renderer.

    Parameters:
    - t: Current video timestamp in seconds.
    - events: List of validated Event models or event dicts.
    - background: Original background image as RGB uint8 NumPy array (e.g. 1024x570).
    - return_pen_state: If True, also return pen cursor state.

    Returns:
    - Annotated RGB uint8 NumPy array matching background dimensions.
    """
    h, w, _ = background.shape
    scale = 2.0  # 2x supersampling resolution
    w2 = int(w * scale)
    h2 = int(h * scale)

    # Convert events to dicts and collect render states
    all_highlights: List[Tuple[StrokePath, List[Tuple[float, float]]]] = []
    all_inks: List[Tuple[StrokePath, List[Tuple[float, float]]]] = []
    active_cursor: Optional[Tuple[float, float, Tuple[int, int, int]]] = None

    for evt in events:
        evt_dict = evt.model_dump() if isinstance(evt, Event) else dict(evt)
        # Un-normalize [0, 1] coordinates if present
        box = evt_dict.get("bbox") or evt_dict.get("resolved_bbox")
        if box and len(box) == 4 and all(0.0 <= float(v) <= 1.0 for v in box) and (box[2] > box[0] or box[3] > box[1]):
            evt_dict["bbox"] = [
                round(float(box[0]) * w, 1),
                round(float(box[1]) * h, 1),
                round(float(box[2]) * w, 1),
                round(float(box[3]) * h, 1),
            ]
            evt_dict["resolved_bbox"] = list(evt_dict["bbox"])

        t_start = float(evt_dict.get("t_start", 0.0))
        if t <= t_start:
            continue

        timeline = EventStrokesTimeline(evt_dict)
        visible_strokes, tip = timeline.get_render_state(t)

        for stroke, pts in visible_strokes:
            if stroke.is_highlight:
                all_highlights.append((stroke, pts))
            else:
                all_inks.append((stroke, pts))

        if tip is not None:
            active_cursor = tip

    # If no annotations visible, return copy of background directly
    if not all_highlights and not all_inks and active_cursor is None:
        canvas_out = background.copy()
        if return_pen_state:
            return (canvas_out, None)
        return canvas_out

    # 1. Upscale background copy to 2x canvas for supersampled compositing
    canvas_2x = cv2.resize(background, (w2, h2), interpolation=cv2.INTER_LINEAR).astype(
        np.float32
    )

    # 2. Render highlights onto 2x transparent layer and composite via Multiply blend
    if all_highlights:
        hl_surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, w2, h2)
        hl_ctx = cairo.Context(hl_surface)
        hl_ctx.scale(scale, scale)
        hl_ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        hl_ctx.set_line_join(cairo.LINE_JOIN_ROUND)

        for stroke, pts in all_highlights:
            if len(pts) < 2:
                continue
            r, g, b = stroke.color[0] / 255.0, stroke.color[1] / 255.0, stroke.color[2] / 255.0
            hl_ctx.set_source_rgba(r, g, b, 1.0)
            hl_ctx.set_line_width(stroke.thickness)
            hl_ctx.move_to(pts[0][0], pts[0][1])
            for p in pts[1:]:
                hl_ctx.line_to(p[0], p[1])
            hl_ctx.stroke()

        # Extract highlight buffer (BGRA)
        hl_buf = hl_surface.get_data()
        hl_arr = np.frombuffer(hl_buf, dtype=np.uint8).reshape((h2, w2, 4))
        hl_alpha_mask = hl_arr[:, :, 3].astype(np.float32) / 255.0

        # Multiply blending formula:
        # result = base * (1 - alpha * mask) + (base * color / 255) * (alpha * mask)
        # Default highlight color: (255, 229, 0)
        hl_color = np.array([255.0, 229.0, 0.0], dtype=np.float32).reshape((1, 1, 3))
        eff_alpha = (hl_alpha_mask[:, :, np.newaxis] * 0.35).astype(np.float32)
        multiply_term = (canvas_2x * hl_color) / 255.0
        canvas_2x = (1.0 - eff_alpha) * canvas_2x + eff_alpha * multiply_term

    # 3. Render ink strokes onto 2x transparent layer and composite via Alpha blend
    if all_inks or active_cursor is not None:
        ink_surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, w2, h2)
        ink_ctx = cairo.Context(ink_surface)
        ink_ctx.scale(scale, scale)
        ink_ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ink_ctx.set_line_join(cairo.LINE_JOIN_ROUND)

        for stroke, pts in all_inks:
            if len(pts) < 2:
                if len(pts) == 1:
                    # Single point / dot
                    r, g, b = stroke.color[0] / 255.0, stroke.color[1] / 255.0, stroke.color[2] / 255.0
                    ink_ctx.set_source_rgba(r, g, b, stroke.alpha)
                    ink_ctx.arc(pts[0][0], pts[0][1], stroke.thickness * 0.5, 0, 2 * math.pi)
                    ink_ctx.fill()
                continue

            r, g, b = stroke.color[0] / 255.0, stroke.color[1] / 255.0, stroke.color[2] / 255.0
            ink_ctx.set_source_rgba(r, g, b, stroke.alpha)
            ink_ctx.set_line_width(stroke.thickness)

            if stroke.is_dashed:
                ink_ctx.set_dash([8.0, 6.0])
            else:
                ink_ctx.set_dash([])

            ink_ctx.move_to(pts[0][0], pts[0][1])
            for p in pts[1:]:
                ink_ctx.line_to(p[0], p[1])
            ink_ctx.stroke()

        # Render pen-tip cursor if actively drawing
        if active_cursor is not None:
            tip_x, tip_y, c_color = active_cursor
            ink_ctx.set_dash([])
            _draw_pen_indicator(ink_ctx, tip_x, tip_y, c_color)

        # Extract ink buffer (BGRA) and alpha composite
        ink_buf = ink_surface.get_data()
        ink_arr = np.frombuffer(ink_buf, dtype=np.uint8).reshape((h2, w2, 4))
        # Cairo ARGB32 holds B, G, R, A in little-endian order
        ink_rgb = ink_arr[:, :, [2, 1, 0]].astype(np.float32)
        ink_alpha = (ink_arr[:, :, 3].astype(np.float32) / 255.0)[:, :, np.newaxis]

        canvas_2x = canvas_2x * (1.0 - ink_alpha) + ink_rgb * ink_alpha

    # 4. Downscale 2x canvas to exact target dimensions using area anti-aliasing (INTER_AREA)
    final_canvas_2x = np.clip(canvas_2x, 0.0, 255.0).astype(np.uint8)
    final_canvas = cv2.resize(final_canvas_2x, (w, h), interpolation=cv2.INTER_AREA)

    cursor_dict = None
    if active_cursor is not None:
        cursor_dict = {
            "position": (active_cursor[0], active_cursor[1]),
            "color": active_cursor[2],
            "is_drawing": True,
        }

    if return_pen_state:
        return (final_canvas, cursor_dict)
    return final_canvas


# -----------------------------------------------------------------------------
# Backward-compatibility stubs and registry
# -----------------------------------------------------------------------------


def render_highlight(img: np.ndarray, event: Event, progress: float) -> np.ndarray:
    """Legacy helper for backward compatibility."""
    return frame(event.t_start + progress * (event.t_end - event.t_start), [event], img)


RENDERERS: Dict[str, Any] = {
    "highlight": render_highlight,
}
