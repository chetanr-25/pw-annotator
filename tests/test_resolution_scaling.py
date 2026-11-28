"""Unit tests for arbitrary image resolution and coordinate scaling."""

import json
import unittest
import numpy as np

from src.cli import scale_event_data_if_needed
from src.render import frame
from src.schema import AnnotationPlan, Event
from src.validate import resolve_and_validate


class TestResolutionAndCoordinateScaling(unittest.TestCase):
    """Test suite verifying support for arbitrary resolutions and coordinate normalization."""

    def setUp(self):
        self.mock_transcript = {
            "duration": 45.0,
            "words": [
                {"word": "Let's", "start": 1.0, "end": 1.5},
                {"word": "calculate", "start": 2.0, "end": 2.5},
                {"word": "speed", "start": 5.0, "end": 5.5},
            ],
        }

    def test_validate_with_1024x575_image(self):
        """Verify that an image with 575px height (such as the user's uploaded slide) validates cleanly."""
        regions = [
            {"id": "r1", "text": "Header", "bbox": [50.0, 30.0, 500.0, 80.0], "level": "line", "confidence": 0.99},
            {"id": "r2", "text": "Bottom Option", "bbox": [50.0, 510.0, 450.0, 565.0], "level": "line", "confidence": 0.99},
        ]
        zones = [
            {"id": "free_1", "bbox": [520.0, 100.0, 1000.0, 560.0], "hint": "right_of_options"},
        ]
        events = [
            {
                "id": "evt_1",
                "type": "highlight",
                "t_start": 2.0,
                "t_end": 3.0,
                "target": "r2",
                "anchor_word_index": 1,
            },
            {
                "id": "evt_2",
                "type": "write",
                "t_start": 5.0,
                "t_end": 8.0,
                "zone": "free_1",
                "text": "v = 100 / 20 = 5 m/s",
                "anchor_word_index": 2,
            },
        ]

        result = resolve_and_validate(
            events=events,
            regions=regions,
            zones=zones,
            transcript=self.mock_transcript,
            image_shape=(1024, 575),
        )

        self.assertEqual(result["status"], "validated")
        self.assertEqual(result["image_dimensions"]["width"], 1024)
        self.assertEqual(result["image_dimensions"]["height"], 575)
        # Event 1 target should be r2 bbox [50.0, 510.0, 450.0, 565.0]
        self.assertEqual(result["events"][0]["resolved_bbox"], [50.0, 510.0, 450.0, 565.0])

    def test_validate_with_1080p_slide(self):
        """Verify that a 1920x1080 Full-HD slide scales fonts proportionally and validates bounds."""
        regions = [
            {"id": "r1", "text": "Question in 1080p", "bbox": [100.0, 100.0, 1200.0, 200.0], "level": "line", "confidence": 0.99},
        ]
        zones = [
            {"id": "free_1", "bbox": [100.0, 250.0, 1800.0, 1000.0], "hint": "solution_zone"},
        ]
        events = [
            {
                "id": "evt_1",
                "type": "write",
                "t_start": 2.0,
                "t_end": 5.0,
                "zone": "free_1",
                "text": "Solution: Speed = Distance / Time",
                "anchor_word_index": 1,
            }
        ]

        result = resolve_and_validate(
            events=events,
            regions=regions,
            zones=zones,
            transcript=self.mock_transcript,
            image_shape=(1920, 1080),
        )

        self.assertEqual(result["status"], "validated")
        self.assertEqual(result["image_dimensions"]["width"], 1920)
        self.assertEqual(result["image_dimensions"]["height"], 1080)
        # Font size on 1080p should scale up from 26pt (roughly 1080/570 * 26 ≈ 49.3pt)
        self.assertGreater(result["events"][0]["font_size"], 40.0)

    def test_validate_with_normalized_coordinates(self):
        """Verify that normalized [0, 1] coordinates are correctly un-normalized to pixel space."""
        regions = [
            {"id": "r1", "text": "Sample", "bbox": [0.1, 0.1, 0.4, 0.3], "level": "line", "confidence": 0.99},
        ]
        zones = [
            {"id": "free_1", "bbox": [0.45, 0.1, 0.95, 0.9], "hint": "workspace"},
        ]
        events = [
            {
                "id": "evt_norm",
                "type": "box",
                "t_start": 2.0,
                "t_end": 4.0,
                "target": "r1",
                "anchor_word_index": 1,
                "resolved_bbox": [0.1, 0.1, 0.4, 0.3],
            }
        ]

        result = resolve_and_validate(
            events=events,
            regions=regions,
            zones=zones,
            transcript=self.mock_transcript,
            image_shape=(1000, 500),
        )

        self.assertEqual(result["status"], "validated")
        # [0.1, 0.1, 0.4, 0.3] on 1000x500 canvas -> [100.0, 50.0, 400.0, 150.0]
        self.assertEqual(result["events"][0]["resolved_bbox"], [100.0, 50.0, 400.0, 150.0])

    def test_scale_event_data_if_needed(self):
        """Verify scale_event_data_if_needed in src.cli correctly scales coordinates and primitives."""
        raw_data = {
            "image_dimensions": {"width": 1024, "height": 570},
            "events": [
                {
                    "id": "evt_box",
                    "type": "box",
                    "t_start": 1.0,
                    "t_end": 3.0,
                    "bbox": [100.0, 100.0, 200.0, 200.0],
                    "resolved_bbox": [100.0, 100.0, 200.0, 200.0],
                    "font_size": 24.0,
                    "resolved_primitives": [
                        {
                            "type": "line",
                            "points": [[100.0, 100.0], [200.0, 200.0]],
                            "thickness": 3.0,
                        }
                    ],
                }
            ],
        }

        # Scale from 1024x570 to 2048x1140 (exact 2x scale)
        scaled_data, sx, sy = scale_event_data_if_needed(raw_data, 2048, 1140)

        self.assertAlmostEqual(sx, 2.0, places=2)
        self.assertAlmostEqual(sy, 2.0, places=2)
        ev = scaled_data["events"][0]
        self.assertEqual(ev["bbox"], [200.0, 200.0, 400.0, 400.0])
        self.assertEqual(ev["resolved_bbox"], [200.0, 200.0, 400.0, 400.0])
        self.assertEqual(ev["font_size"], 48.0)
        self.assertEqual(ev["resolved_primitives"][0]["points"], [[200.0, 200.0], [400.0, 400.0]])
        self.assertEqual(ev["resolved_primitives"][0]["thickness"], 6.0)

    def test_render_frame_deterministic_arbitrary_resolution(self):
        """Verify frame rendering executes without crash on an arbitrary 1280x720 canvas."""
        bg = np.full((720, 1280, 3), 255, dtype=np.uint8)
        events = [
            Event(
                id="e1",
                type="highlight",
                t_start=1.0,
                t_end=3.0,
                bbox=[100.0, 100.0, 400.0, 150.0],
            ),
            Event(
                id="e2",
                type="tick",
                t_start=2.0,
                t_end=4.0,
                bbox=[500.0, 200.0, 560.0, 260.0],
            ),
        ]

        rendered = frame(t=2.5, events=events, background=bg)
        self.assertEqual(rendered.shape, (720, 1280, 3))
        # Ensure frame is not completely white (annotations were rendered)
        self.assertFalse(np.array_equal(rendered, bg))

    def test_speed_question_writing_space_allocation(self):
        """Test the exact PW speed question image with formula, substitution, and final answer."""
        import cv2
        import os
        from src.analyze_image import run_easyocr, filter_and_group_ocr, detect_free_zones

        img_path = "/Users/chetanr/.gemini/antigravity/brain/4df98d55-fc87-4519-81b9-fbfca7339cd5/.user_uploaded/media_1795873458797_95add061.jpg"
        if not os.path.isfile(img_path):
            self.skipTest("Uploaded test image not found")

        bgr = cv2.imread(img_path)
        h, w, _ = bgr.shape
        raw = run_easyocr(img_path)
        lines, tokens = filter_and_group_ocr(raw, bgr.shape)
        zones = detect_free_zones(bgr, lines)

        # 1. Verify every detected zone satisfies strict geometric bounding constraints
        self.assertGreater(len(zones), 0, "At least one valid free zone must be detected")
        for z in zones:
            zx1, zy1, zx2, zy2 = z["bbox"]
            self.assertLess(zx1, zx2, f"Zone {z['id']} has invalid x: {zx1} >= {zx2}")
            self.assertLess(zy1, zy2, f"Zone {z['id']} has invalid y: {zy1} >= {zy2}")
            self.assertGreaterEqual(zx1, 0.0, f"Zone {z['id']} x1 < 0: {zx1}")
            self.assertGreaterEqual(zy1, 0.0, f"Zone {z['id']} y1 < 0: {zy1}")
            self.assertLessEqual(zx2, float(w), f"Zone {z['id']} x2 > w: {zx2} > {w}")
            self.assertLessEqual(zy2, float(h), f"Zone {z['id']} y2 > h: {zy2} > {h}")
            # Ensure width and height are spacious and positive
            self.assertGreaterEqual(zx2 - zx1, 100.0)
            self.assertGreaterEqual(zy2 - zy1, 60.0)

        # 2. Allocate the 3 required writing events:
        # - Formula: Speed = Distance / Time
        # - Substitution: 100 / 20
        # - Final answer: 5 m/s
        events = [
            {
                "id": "evt_formula",
                "type": "write",
                "zone": "free_1",
                "text": "Speed = Distance / Time",
                "t_start": 2.0,
                "t_end": 6.0,
                "anchor_word_index": 1,
            },
            {
                "id": "evt_subst",
                "type": "write",
                "zone": "free_1",
                "text": "Speed = 100 / 20",
                "t_start": 7.0,
                "t_end": 11.0,
                "anchor_word_index": 2,
            },
            {
                "id": "evt_ans",
                "type": "write",
                "zone": "free_1",
                "text": "Speed = 5 m/s",
                "t_start": 12.0,
                "t_end": 16.0,
                "anchor_word_index": 3,
            },
        ]

        transcript = {
            "duration": 40.0,
            "words": [
                {"word": "w0", "start": 0.0, "end": 0.5},
                {"word": "w1", "start": 2.0, "end": 2.5},
                {"word": "w2", "start": 7.0, "end": 7.5},
                {"word": "w3", "start": 12.0, "end": 12.5},
            ],
        }

        result = resolve_and_validate(
            events=events,
            regions=lines + tokens,
            zones=zones,
            transcript=transcript,
            image_shape=(w, h),
        )

        self.assertEqual(result["status"], "validated")
        self.assertEqual(len(result["events"]), 3)

        # Verify that all 3 events stacked vertically without overlapping
        b0 = result["events"][0]["resolved_bbox"]
        b1 = result["events"][1]["resolved_bbox"]
        b2 = result["events"][2]["resolved_bbox"]

        # Ensure positive widths and heights for each
        for ev in result["events"]:
            box = ev["resolved_bbox"]
            self.assertGreater(box[2], box[0], f"Event {ev['id']} has non-positive width: {box}")
            self.assertGreater(box[3], box[1], f"Event {ev['id']} has non-positive height: {box}")
            # Ensure inside slide boundaries
            self.assertGreaterEqual(box[0], 0.0)
            self.assertGreaterEqual(box[1], 0.0)
            self.assertLessEqual(box[2], float(w))
            self.assertLessEqual(box[3], float(h))

        # Ensure strictly vertical sequence without collision
        self.assertLessEqual(b0[3], b1[1], "Event 1 overlaps Event 2 vertically")
        self.assertLessEqual(b1[3], b2[1], "Event 2 overlaps Event 3 vertically")

    def test_zone_fallback_when_preferred_zone_too_small(self):
        """Verify that if a requested zone has insufficient width, layout falls back to an alternative valid zone."""
        mock_zones = [
            {"id": "free_tiny", "bbox": [10.0, 10.0, 40.0, 50.0], "area": 1200},  # width = 30px (too small)
            {"id": "free_large", "bbox": [200.0, 50.0, 800.0, 500.0], "area": 270000},  # width = 600px
        ]
        mock_regions = [
            {"id": "r1", "text": "Question", "bbox": [10.0, 10.0, 150.0, 40.0], "level": "line", "confidence": 0.99}
        ]
        events = [
            {
                "id": "evt_write_fallback",
                "type": "write",
                "zone": "free_tiny",  # Intentionally request tiny zone
                "text": "Speed = Distance / Time",
                "t_start": 2.0,
                "t_end": 5.0,
                "anchor_word_index": 1,
            }
        ]

        result = resolve_and_validate(
            events=events,
            regions=mock_regions,
            zones=mock_zones,
            transcript=self.mock_transcript,
            image_shape=(1024, 570),
        )

        self.assertEqual(result["status"], "validated")
        ev = result["events"][0]
        # Verify it migrated from free_tiny to free_large
        self.assertEqual(ev["zone"], "free_large")
        self.assertIn("zone_fallback_applied", ev)
        self.assertGreater(ev["resolved_bbox"][2], ev["resolved_bbox"][0])



if __name__ == "__main__":
    unittest.main()
