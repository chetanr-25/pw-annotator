"""Unit tests for Phase 6 humanized stroke generation and rendering pipeline."""

import math
import os
import unittest
import numpy as np

from src.schema import Event
from src.strokes import (
    StrokePath,
    chaikin_smooth,
    generate_arrow_strokes,
    generate_box_strokes,
    generate_circle_strokes,
    generate_draw_strokes,
    generate_event_strokes,
    generate_highlight_strokes,
    generate_tick_strokes,
    generate_underline_strokes,
    generate_write_strokes,
)
from src.render import (
    _get_partial_stroke_points,
    ease_in_out,
    frame,
    get_pen_cursor_at,
)


class TestHumanizedStrokes(unittest.TestCase):
    """Test suite covering stroke generation and rendering dynamics."""

    def setUp(self):
        self.sample_bbox = [100.0, 100.0, 300.0, 140.0]
        self.img_w = 1024
        self.img_h = 570
        self.background = np.full((self.img_h, self.img_w, 3), 255, dtype=np.uint8)

    # 1. Every supported annotation type generates valid stroke paths
    def test_all_supported_annotation_types_generate_paths(self):
        """Test that highlight, underline, circle, box, tick, arrow, write, and draw all generate valid strokes."""
        types_to_test = [
            ("highlight", {"bbox": self.sample_bbox, "color": "#FFE500"}),
            ("underline", {"bbox": self.sample_bbox, "color": "#1E50C8"}),
            ("circle", {"bbox": self.sample_bbox, "color": "#D32F2F"}),
            ("box", {"bbox": self.sample_bbox, "color": "#D32F2F"}),
            ("tick", {"bbox": self.sample_bbox, "color": "#2E7D32"}),
            ("arrow", {"bbox": self.sample_bbox, "start": [100.0, 100.0], "end": [250.0, 200.0]}),
            ("write", {"text": "d = √[(x₂ - x₁)² + (y₂ - y₁)²]", "resolved_position": [200.0, 200.0], "font_size": 24.0}),
            (
                "draw",
                {
                    "resolved_zone_bbox": [200.0, 200.0, 600.0, 500.0],
                    "primitives": [
                        {"type": "axis", "x1": 10.0, "y1": 90.0, "x2": 90.0, "y2": 90.0},
                        {"type": "point", "x": 30.0, "y": 70.0, "text": "P"},
                        {"type": "line", "x1": 30.0, "y1": 70.0, "x2": 70.0, "y2": 30.0},
                    ],
                },
            ),
        ]

        for etype, payload in types_to_test:
            evt = {"id": f"test_{etype}", "type": etype, **payload}
            strokes = generate_event_strokes(evt)
            self.assertIsInstance(strokes, list, f"Type '{etype}' did not return list")
            self.assertGreater(len(strokes), 0, f"Type '{etype}' returned empty strokes")
            for s in strokes:
                self.assertIsInstance(s, StrokePath)
                self.assertGreaterEqual(len(s.points), 1)

    # 2. Every path contains valid finite coordinates
    def test_paths_contain_finite_coordinates(self):
        """Test that all generated stroke coordinates are finite non-NaN numbers."""
        test_event = {
            "id": "finite_check",
            "type": "write",
            "text": "d = √(3² + 4²) = 5",
            "resolved_position": [150.0, 150.0],
            "font_size": 26.0,
        }
        strokes = generate_event_strokes(test_event)
        for s in strokes:
            for x, y in s.points:
                self.assertTrue(math.isfinite(x), f"Non-finite x coordinate found: {x}")
                self.assertTrue(math.isfinite(y), f"Non-finite y coordinate found: {y}")

    # 3. Stroke points remain within reasonable image boundaries
    def test_stroke_points_within_reasonable_boundaries(self):
        """Test that stroke points stay within slide canvas boundaries."""
        evt = {
            "id": "bound_check",
            "type": "box",
            "resolved_bbox": [23.0, 195.0, 159.0, 233.0],
        }
        strokes = generate_event_strokes(evt)
        for s in strokes:
            for x, y in s.points:
                self.assertGreaterEqual(x, -10.0)
                self.assertLessEqual(x, self.img_w + 10.0)
                self.assertGreaterEqual(y, -10.0)
                self.assertLessEqual(y, self.img_h + 10.0)

    # 4. Same event ID and inputs produce identical paths (Determinism)
    def test_identical_seed_produces_identical_paths(self):
        """Test strict reproducibility when using identical event ID and inputs."""
        evt1 = {
            "id": "deterministic_evt_42",
            "type": "circle",
            "resolved_bbox": [200.0, 200.0, 350.0, 260.0],
        }
        evt2 = {
            "id": "deterministic_evt_42",
            "type": "circle",
            "resolved_bbox": [200.0, 200.0, 350.0, 260.0],
        }

        s1 = generate_event_strokes(evt1)
        s2 = generate_event_strokes(evt2)

        self.assertEqual(len(s1), len(s2))
        for p1, p2 in zip(s1[0].points, s2[0].points):
            self.assertAlmostEqual(p1[0], p2[0], places=6)
            self.assertAlmostEqual(p1[1], p2[1], places=6)

    # 5. Different event IDs produce different natural variations
    def test_different_seeds_produce_variations(self):
        """Test that different event IDs produce organic variations in jitter and trajectory."""
        evt_a = {
            "id": "variant_A",
            "type": "underline",
            "resolved_bbox": [100.0, 100.0, 300.0, 130.0],
        }
        evt_b = {
            "id": "variant_B",
            "type": "underline",
            "resolved_bbox": [100.0, 100.0, 300.0, 130.0],
        }

        sa = generate_event_strokes(evt_a)
        sb = generate_event_strokes(evt_b)

        # Points should differ slightly due to random phase and tilt
        points_a = sa[0].points
        points_b = sb[0].points
        diffs = [abs(pa[1] - pb[1]) for pa, pb in zip(points_a, points_b)]
        self.assertGreater(max(diffs), 0.05, "Different event IDs generated identical paths")

    # 6. Progressive reveal shows only appropriate portion of path
    def test_progressive_reveal_partial_lengths(self):
        """Test that progressive reveal computes exact partial Euclidean polyline."""
        poly = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0)]
        # Total length is 200.0

        p0, tip0 = _get_partial_stroke_points(poly, 0.0)
        self.assertEqual(len(p0), 1)
        self.assertEqual(tip0, (0.0, 0.0))

        p50, tip50 = _get_partial_stroke_points(poly, 50.0)
        self.assertEqual(tip50, (50.0, 0.0))

        p150, tip150 = _get_partial_stroke_points(poly, 150.0)
        self.assertEqual(tip150, (100.0, 50.0))

        p200, tip200 = _get_partial_stroke_points(poly, 200.0)
        self.assertEqual(tip200, (100.0, 100.0))

    # 7. Pen cursor follows current stroke head
    def test_pen_cursor_follows_stroke_head(self):
        """Test that active pen cursor matches the front of the active stroke."""
        events = [
            {
                "id": "evt_pen",
                "type": "underline",
                "t_start": 1.0,
                "t_end": 3.0,
                "resolved_bbox": [100.0, 100.0, 300.0, 130.0],
                "color": "#1E50C8",
            }
        ]
        # Mid-drawing at t = 2.0
        cursor = get_pen_cursor_at(2.0, events)
        self.assertIsNotNone(cursor)
        self.assertTrue(cursor["is_drawing"])
        self.assertEqual(cursor["color"], (30, 80, 200))
        # Cursor position should be along the underline (~100 to 300)
        cx, cy = cursor["position"]
        self.assertGreaterEqual(cx, 95.0)
        self.assertLessEqual(cx, 305.0)
        self.assertGreaterEqual(cy, 125.0)
        self.assertLessEqual(cy, 140.0)

    # 8. Pen cursor is hidden when idle
    def test_pen_cursor_hidden_when_idle(self):
        """Test that pen cursor is None before start, after finish, and during gaps."""
        events = [
            {
                "id": "evt_idle",
                "type": "box",
                "t_start": 2.0,
                "t_end": 4.0,
                "resolved_bbox": [100.0, 100.0, 200.0, 150.0],
            }
        ]
        # Before start
        self.assertIsNone(get_pen_cursor_at(1.0, events))
        # After completion
        self.assertIsNone(get_pen_cursor_at(5.0, events))

    # 9. Pen-up pauses are respected
    def test_pen_up_pauses_respected(self):
        """Test that multi-stroke elements (e.g. tick) have an idle pause between strokes."""
        tick_event = {
            "id": "evt_tick_pause",
            "type": "tick",
            "t_start": 10.0,
            "t_end": 12.0,
            "resolved_bbox": [50.0, 50.0, 100.0, 100.0],
        }
        # Stroke paths for tick has pen_up_delay on second stroke
        strokes = generate_event_strokes(tick_event)
        self.assertEqual(len(strokes), 2)
        self.assertGreater(strokes[1].pen_up_delay, 0.0)

    # 10. Supersampling and downscaling preserve original output dimensions
    def test_dimensions_preserved_after_supersampling(self):
        """Test that frame output dimensions match the original background exactly (1024x570)."""
        events = [
            {
                "id": "evt_dim",
                "type": "highlight",
                "t_start": 0.0,
                "t_end": 2.0,
                "resolved_bbox": [50.0, 50.0, 200.0, 90.0],
            }
        ]
        rendered = frame(1.0, events, self.background)
        self.assertEqual(rendered.shape, (self.img_h, self.img_w, 3))

    # 11. Highlights use transparency and do not permanently alter background
    def test_highlight_transparency_and_non_destructive(self):
        """Test that highlight uses multiply blending and does not alter background in-place."""
        bg_copy = self.background.copy()
        # Draw a black text block on background copy
        bg_copy[60:80, 60:80] = 0

        events = [
            {
                "id": "evt_hl_blend",
                "type": "highlight",
                "t_start": 0.0,
                "t_end": 2.0,
                "resolved_bbox": [50.0, 50.0, 100.0, 90.0],
                "color": "#FFE500",
            }
        ]
        rendered = frame(2.0, events, bg_copy)

        # 1. Original background copy passed into frame must remain unmodified
        self.assertTrue(
            (bg_copy[60:80, 60:80] == 0).all(), "Background was mutated in-place"
        )
        # 2. Black text underneath highlight must remain dark (multiply preserves black)
        under_text = rendered[70, 70]
        self.assertLess(int(under_text[0]), 20)
        self.assertLess(int(under_text[1]), 20)
        self.assertLess(int(under_text[2]), 20)

        # 3. White background area under highlight should become warm pastel yellow
        white_under_hl = rendered[55, 55]
        self.assertGreater(int(white_under_hl[0]), 200)  # R
        self.assertGreater(int(white_under_hl[1]), 200)  # G
        self.assertLess(int(white_under_hl[2]), 200)  # B is lower for yellow


if __name__ == "__main__":
    unittest.main()
