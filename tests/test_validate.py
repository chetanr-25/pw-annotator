"""Unit tests for Phase 5 annotation validation, layout, synchronization, and collision detection."""

import copy
import json
import os
import unittest

from src.validate import (
    DEFAULT_MIN_EVENT_DURATION,
    DEFAULT_MIN_WRITE_GAP,
    DEFAULT_SYNC_OFFSET,
    compute_text_layout,
    resolve_and_validate,
    wrap_text_to_width,
)


class TestValidate(unittest.TestCase):
    """Test suite for Phase 5 resolve_and_validate."""

    @classmethod
    def setUpClass(cls):
        cls.mock_regions = {
            "r1": {"id": "r1", "bbox": [23.0, 49.0, 717.0, 92.0]},
            "r1_t7": {"id": "r1_t7", "bbox": [481.5, 49.0, 493.9, 92.0]},
            "r4": {"id": "r4", "bbox": [23.0, 195.0, 159.0, 233.0]},
        }
        cls.mock_zones = {
            "free_1": {
                "id": "free_1",
                "bbox": [200.0, 160.0, 1000.0, 550.0],
                "area": 312000,
            }
        }
        cls.mock_transcript = {
            "duration": 70.81,
            "words": [
                {"word": "Hello", "start": 0.53, "end": 1.13},
                {"word": "points", "start": 5.43, "end": 5.79},
                {"word": "formula", "start": 17.07, "end": 17.50},
                {"word": "calc", "start": 36.31, "end": 37.00},
            ],
        }

    # 1. Correct target ID to pixel bounding-box resolution
    def test_target_id_resolution(self):
        """Verify target ID is resolved to the exact pixel bbox in regions."""
        events = [
            {"id": "e1", "type": "highlight", "target": "r1_t7", "t_start": 5.43, "t_end": 7.0}
        ]
        res = resolve_and_validate(events, self.mock_regions, self.mock_zones, self.mock_transcript)
        self.assertEqual(res["events"][0]["resolved_bbox"], [481.5, 49.0, 493.9, 92.0])

    # 2. Correct free-zone coordinate resolution
    def test_free_zone_resolution(self):
        """Verify free zone resolves correctly and positions write event inside zone boundaries."""
        events = [
            {"id": "e_write", "type": "write", "zone": "free_1", "text": "d = 5 units", "t_start": 17.07, "t_end": 20.0}
        ]
        res = resolve_and_validate(events, self.mock_regions, self.mock_zones, self.mock_transcript)
        evt = res["events"][0]
        self.assertEqual(evt["resolved_zone_bbox"], [200.0, 160.0, 1000.0, 550.0])
        # Position should be inside zone: x >= 200, y >= 160
        self.assertGreaterEqual(evt["resolved_position"][0], 200.0)
        self.assertGreaterEqual(evt["resolved_position"][1], 160.0)

    # 3. Text wrapping and font-size fitting
    def test_text_wrapping_and_fitting(self):
        """Verify long text wraps into multiple lines and fits within available width."""
        long_text = "This is a very long line of mathematical reasoning that must wrap across multiple lines"
        lines, font_size, line_h, block_w, block_h = compute_text_layout(
            text=long_text,
            avail_w=300.0,
            avail_h=200.0,
            preferred_font_size=24.0,
            min_font_size=14.0,
        )
        self.assertGreater(len(lines), 1, "Long text must wrap into multiple lines")
        self.assertLessEqual(block_w, 300.0)
        self.assertLessEqual(block_h, 200.0)

    # 4. Text that cannot fit even at minimum font size raises a clear error
    def test_text_overflow_raises_error(self):
        """Verify that oversized text that cannot fit within tiny bounds raises ValueError."""
        huge_text = "A " * 300
        with self.assertRaises(ValueError) as ctx:
            compute_text_layout(
                text=huge_text,
                avail_w=50.0,
                avail_h=30.0,
                preferred_font_size=20.0,
                min_font_size=14.0,
            )
        self.assertIn("cannot fit", str(ctx.exception))

    # 5. Writing events are stacked without spatial overlap
    def test_writing_events_vertical_stacking(self):
        """Verify successive writing events in the same zone stack vertically without overlap."""
        events = [
            {"id": "w1", "type": "write", "zone": "free_1", "text": "Step 1: Formula", "t_start": 10.0, "t_end": 15.0},
            {"id": "w2", "type": "write", "zone": "free_1", "text": "Step 2: Substitution", "t_start": 20.0, "t_end": 25.0},
            {"id": "w3", "type": "write", "zone": "free_1", "text": "Step 3: Answer", "t_start": 30.0, "t_end": 35.0},
        ]
        res = resolve_and_validate(events, self.mock_regions, self.mock_zones, self.mock_transcript)
        evts = res["events"]

        # Ensure vertical positions strictly increase: y1_bottom < y2_top
        self.assertLessEqual(evts[0]["resolved_bbox"][3], evts[1]["resolved_bbox"][1])
        self.assertLessEqual(evts[1]["resolved_bbox"][3], evts[2]["resolved_bbox"][1])

    # 6. Overlapping writing bounding boxes are detected
    def test_overlapping_writing_boxes_rejected(self):
        """Verify that two manually colliding write bounding boxes raise a collision ValueError."""
        events = [
            {
                "id": "w1",
                "type": "write",
                "zone": "free_1",
                "text": "Step 1",
                "t_start": 10.0,
                "t_end": 15.0,
                "resolved_bbox": [250.0, 200.0, 400.0, 250.0],
            },
            {
                "id": "w2",
                "type": "write",
                "zone": "free_1",
                "text": "Step 2",
                "t_start": 20.0,
                "t_end": 25.0,
                # Force direct spatial overlap with w1
                "resolved_bbox": [260.0, 210.0, 420.0, 260.0],
            },
        ]
        # Bypassing cursor layout by passing resolved_bbox directly
        with self.assertRaises(ValueError) as ctx:
            resolve_and_validate(events, self.mock_regions, self.mock_zones, self.mock_transcript)
        self.assertIn("Spatial collision detected", str(ctx.exception))

    # 7. A highlight over its intended target is allowed
    def test_highlight_over_target_allowed(self):
        """Verify that a highlight event overlapping its own target is permitted."""
        events = [
            {"id": "h1", "type": "highlight", "target": "r1", "t_start": 5.0, "t_end": 8.0},
            {"id": "h2", "type": "highlight", "target": "r1", "t_start": 8.5, "t_end": 10.0},
        ]
        res = resolve_and_validate(events, self.mock_regions, self.mock_zones, self.mock_transcript)
        self.assertEqual(len(res["events"]), 2)

    # 8. Unintended spatial collisions are rejected
    def test_unintended_collision_rejected(self):
        """Verify that a write event colliding with a target region is rejected."""
        mock_regions_with_target = dict(self.mock_regions)
        mock_regions_with_target["target_in_zone"] = {
            "id": "target_in_zone",
            "bbox": [250.0, 200.0, 350.0, 240.0],
        }
        events = [
            {"id": "b1", "type": "box", "target": "target_in_zone", "t_start": 60.0, "t_end": 62.0},
            {
                "id": "w_collide",
                "type": "write",
                "zone": "free_1",
                "text": "Colliding write",
                "t_start": 50.0,
                "t_end": 55.0,
                # Placed inside free_1 [200..1000, 160..550] but overlapping target_in_zone
                "resolved_bbox": [240.0, 190.0, 360.0, 250.0],
            },
        ]
        with self.assertRaises(ValueError) as ctx:
            resolve_and_validate(events, mock_regions_with_target, self.mock_zones, self.mock_transcript)
        self.assertIn("Spatial collision", str(ctx.exception))

    # 9. The 0.3-second synchronization offset is applied correctly
    def test_sync_offset_application(self):
        """Verify t_start is decremented by sync_offset and original_t_start is preserved."""
        events = [
            {"id": "e1", "type": "highlight", "target": "r1_t7", "t_start": 5.43, "t_end": 7.0}
        ]
        res = resolve_and_validate(
            events, self.mock_regions, self.mock_zones, self.mock_transcript, sync_offset=0.3
        )
        evt = res["events"][0]
        self.assertEqual(evt["original_t_start"], 5.43)
        self.assertEqual(evt["t_start"], 5.13)
        self.assertEqual(evt["sync_offset_applied"], 0.3)

    # 10. The offset is not applied twice
    def test_sync_offset_not_applied_twice(self):
        """Verify that calling resolve_and_validate on already offset events does not re-apply offset."""
        events = [
            {"id": "e1", "type": "highlight", "target": "r1_t7", "t_start": 5.43, "t_end": 7.0}
        ]
        res1 = resolve_and_validate(events, self.mock_regions, self.mock_zones, self.mock_transcript, sync_offset=0.3)
        # Pass already validated events back in
        res2 = resolve_and_validate(res1["events"], self.mock_regions, self.mock_zones, self.mock_transcript, sync_offset=0.3)
        self.assertEqual(res2["events"][0]["t_start"], 5.13)
        self.assertEqual(res2["events"][0]["original_t_start"], 5.43)

    # 11. Events starting before zero are handled correctly
    def test_negative_start_clamped_to_zero(self):
        """Verify that if t_start - sync_offset < 0, it is safely clamped to 0.0."""
        events = [
            {"id": "e_early", "type": "highlight", "target": "r1", "t_start": 0.15, "t_end": 1.0}
        ]
        res = resolve_and_validate(events, self.mock_regions, self.mock_zones, self.mock_transcript, sync_offset=0.3)
        self.assertEqual(res["events"][0]["t_start"], 0.0)

    # 12. Events extending beyond audio duration are rejected
    def test_event_beyond_audio_duration_rejected(self):
        """Verify event with t_end > audio_duration raises ValueError."""
        events = [
            {"id": "e_over", "type": "highlight", "target": "r1", "t_start": 65.0, "t_end": 85.0}  # audio is 70.81s
        ]
        with self.assertRaises(ValueError) as ctx:
            resolve_and_validate(events, self.mock_regions, self.mock_zones, self.mock_transcript)
        self.assertIn("extends beyond audio duration", str(ctx.exception))

    # 13. Consecutive writing events have the required 0.15-second gap
    def test_consecutive_writing_events_gap(self):
        """Verify that if two write events are too close, the second is adjusted to maintain gap."""
        events = [
            {"id": "w1", "type": "write", "zone": "free_1", "text": "Step 1", "t_start": 10.0, "t_end": 15.0},
            # Starts only 0.05s after w1 ends (less than 0.15s)
            {"id": "w2", "type": "write", "zone": "free_1", "text": "Step 2", "t_start": 15.05, "t_end": 18.0},
        ]
        res = resolve_and_validate(events, self.mock_regions, self.mock_zones, self.mock_transcript, sync_offset=0.0, min_write_gap=0.15)
        evts = res["events"]
        self.assertGreaterEqual(evts[1]["t_start"] - evts[0]["t_end"], 0.15)
        self.assertEqual(evts[1]["t_start"], 15.15)

    # 14. Events outside image boundaries are rejected
    def test_outside_image_boundaries_rejected(self):
        """Verify that bounding boxes extending outside (0, 0, 1024, 570) raise ValueError."""
        events = [
            {
                "id": "e_out",
                "type": "highlight",
                "target": "r1",
                "t_start": 5.0,
                "t_end": 7.0,
                "resolved_bbox": [950.0, 100.0, 1200.0, 200.0],  # 1200 > 1024
            }
        ]
        with self.assertRaises(ValueError) as ctx:
            resolve_and_validate(events, self.mock_regions, self.mock_zones, self.mock_transcript, image_shape=(1024, 570))
        self.assertIn("outside slide image boundaries", str(ctx.exception))

    # 15. Resolved JSON has the expected structure
    def test_resolved_json_structure(self):
        """Verify output contains status, metadata, layout details, and resolved coordinates."""
        events = [
            {"id": "h1", "type": "highlight", "target": "r1", "t_start": 5.43, "t_end": 8.0},
            {"id": "w1", "type": "write", "zone": "free_1", "text": "d = 5 units", "t_start": 20.0, "t_end": 25.0},
        ]
        res = resolve_and_validate(events, self.mock_regions, self.mock_zones, self.mock_transcript)
        self.assertEqual(res["status"], "validated")
        self.assertEqual(res["validated_event_count"], 2)
        self.assertIn("image_dimensions", res)
        self.assertIn("referenced_regions", res)
        self.assertIn("referenced_zones", res)
        self.assertIn("events", res)

        w_evt = res["events"][1]
        self.assertIn("font_size", w_evt)
        self.assertIn("line_height", w_evt)
        self.assertIn("layout", w_evt)
        self.assertIn("resolved_bbox", w_evt)


if __name__ == "__main__":
    unittest.main()
