"""Unit tests for annotation planner schema, coordinate resolution, and manual fallback."""

import json
import os
import unittest
from unittest.mock import MagicMock, patch

from pydantic import ValidationError

from src.planner import (
    AnnotationEvent,
    AnnotationPlan,
    DrawingPrimitive,
    plan_annotations_with_gemini,
    resolve_coordinates,
    run_planner,
    validate_plan_against_context,
)


class TestPlanner(unittest.TestCase):
    """Test suite for Phase 4 Annotation Planner."""

    @classmethod
    def setUpClass(cls):
        cls.mock_words = [
            {"word": "Hello", "start": 0.53, "end": 1.13},
            {"word": "points", "start": 5.13, "end": 5.43},
            {"word": "A", "start": 5.43, "end": 5.79},
            {"word": "formula", "start": 17.07, "end": 17.50},
        ]
        cls.mock_regions = {
            "r1": {"id": "r1", "bbox": [23.0, 49.0, 717.0, 92.0]},
            "r1_t7": {"id": "r1_t7", "bbox": [481.5, 49.0, 493.9, 92.0]},
        }
        cls.mock_free_zones = {
            "free_1": {
                "id": "free_1",
                "bbox": [200.0, 160.0, 1000.0, 550.0],
                "area": 312000,
            }
        }

    # 1. Pydantic schema accepts a valid annotation event
    def test_valid_annotation_event_accepted(self):
        """Verify that a valid target-based and zone-based event are accepted."""
        evt_target = AnnotationEvent(
            id="evt_1",
            type="highlight",
            anchor_word_index=2,
            t_start=5.43,
            t_end=6.80,
            target="r1_t7",
        )
        self.assertEqual(evt_target.id, "evt_1")
        self.assertEqual(evt_target.duration, 1.37)

        evt_zone = AnnotationEvent(
            id="evt_2",
            type="write",
            anchor_word_index=3,
            t_start=17.07,
            t_end=22.00,
            zone="free_1",
            text="d = √(x² + y²)",
            local_position=[10.0, 20.0],
        )
        self.assertEqual(evt_zone.id, "evt_2")
        self.assertEqual(evt_zone.type, "write")

    # 2. Invalid event types are rejected
    def test_invalid_event_type_rejected(self):
        """Verify that an unsupported event type raises a ValidationError."""
        with self.assertRaises(ValidationError):
            AnnotationEvent(
                id="evt_bad",
                type="laser_pointer",  # Invalid type
                anchor_word_index=0,
                t_start=0.53,
                t_end=1.50,
                target="r1",
            )

    # 3. Duplicate event IDs are rejected
    def test_duplicate_event_ids_rejected(self):
        """Verify that duplicate event IDs in an AnnotationPlan raise ValidationError."""
        evt1 = {
            "id": "evt_dup",
            "type": "highlight",
            "anchor_word_index": 2,
            "t_start": 5.43,
            "t_end": 6.50,
            "target": "r1_t7",
        }
        evt2 = {
            "id": "evt_dup",  # Duplicate ID
            "type": "write",
            "anchor_word_index": 3,
            "t_start": 17.07,
            "t_end": 20.00,
            "zone": "free_1",
            "text": "sample text",
        }
        with self.assertRaises(ValidationError) as ctx:
            AnnotationPlan(events=[evt1, evt2])
        self.assertIn("Duplicate event ID", str(ctx.exception))

    # 4. Missing target or zone IDs are rejected
    def test_missing_target_or_zone_rejected(self):
        """Verify target-based events require target, and zone-based require zone."""
        # Highlight missing target
        with self.assertRaises(ValidationError) as ctx1:
            AnnotationEvent(
                id="evt_no_target",
                type="highlight",
                anchor_word_index=2,
                t_start=5.43,
                t_end=6.50,
            )
        self.assertIn("requires 'target'", str(ctx1.exception))

        # Write missing zone
        with self.assertRaises(ValidationError) as ctx2:
            AnnotationEvent(
                id="evt_no_zone",
                type="write",
                anchor_word_index=3,
                t_start=17.07,
                t_end=20.00,
                text="sample",
            )
        self.assertIn("requires 'zone'", str(ctx2.exception))

        # Highlight with zone specified (invalid combination)
        with self.assertRaises(ValidationError):
            AnnotationEvent(
                id="evt_bad_combo",
                type="highlight",
                anchor_word_index=2,
                t_start=5.43,
                t_end=6.50,
                target="r1_t7",
                zone="free_1",
            )

    # 5. Invalid transcript word indexes are rejected
    def test_invalid_transcript_word_index_rejected(self):
        """Verify that out-of-bounds anchor_word_index is caught in contextual validation."""
        plan = AnnotationPlan(
            events=[
                AnnotationEvent(
                    id="evt_out_of_bounds",
                    type="highlight",
                    anchor_word_index=999,  # Out of bounds
                    t_start=5.43,
                    t_end=6.50,
                    target="r1_t7",
                )
            ]
        )
        with self.assertRaises(ValueError) as ctx:
            validate_plan_against_context(
                plan,
                self.mock_words,
                set(self.mock_regions.keys()),
                set(self.mock_free_zones.keys()),
            )
        self.assertIn("anchor_word_index 999 is out of bounds", str(ctx.exception))

    # 6. Event timestamps match their anchor words
    def test_timestamp_matching_anchor_word(self):
        """Verify that mismatched t_start is rejected."""
        plan = AnnotationPlan(
            events=[
                AnnotationEvent(
                    id="evt_bad_ts",
                    type="highlight",
                    anchor_word_index=2,  # word 'A' has start = 5.43
                    t_start=12.00,        # Mismatched timestamp
                    t_end=14.00,
                    target="r1_t7",
                )
            ]
        )
        with self.assertRaises(ValueError) as ctx:
            validate_plan_against_context(
                plan,
                self.mock_words,
                set(self.mock_regions.keys()),
                set(self.mock_free_zones.keys()),
            )
        self.assertIn("does not match anchor word", str(ctx.exception))

    # 7. Target region IDs resolve to correct pixel bounding boxes
    def test_target_region_resolution(self):
        """Verify target region ID resolves to original pixel bbox."""
        plan = AnnotationPlan(
            events=[
                AnnotationEvent(
                    id="evt_1",
                    type="highlight",
                    anchor_word_index=2,
                    t_start=5.43,
                    t_end=6.50,
                    target="r1_t7",
                )
            ]
        )
        resolved = resolve_coordinates(plan, self.mock_regions, self.mock_free_zones)
        self.assertEqual(len(resolved), 1)
        self.assertEqual(resolved[0]["resolved_bbox"], [481.5, 49.0, 493.9, 92.0])

    # 8. Free-zone local coordinates convert correctly into pixel coordinates
    def test_free_zone_coordinate_conversion(self):
        """Verify local 0-100 coordinates map proportionally to free-zone bbox."""
        # Free zone bbox: [200.0, 160.0, 1000.0, 550.0] -> width = 800, height = 390
        plan = AnnotationPlan(
            events=[
                AnnotationEvent(
                    id="evt_draw",
                    type="draw",
                    anchor_word_index=3,
                    t_start=17.07,
                    t_end=20.00,
                    zone="free_1",
                    primitives=[
                        DrawingPrimitive(
                            type="line",
                            x1=10.0,  # 200 + 0.10 * 800 = 280.0
                            y1=20.0,  # 160 + 0.20 * 390 = 238.0
                            x2=50.0,  # 200 + 0.50 * 800 = 600.0
                            y2=60.0,  # 160 + 0.60 * 390 = 394.0
                        )
                    ],
                )
            ]
        )
        resolved = resolve_coordinates(plan, self.mock_regions, self.mock_free_zones)
        prim = resolved[0]["resolved_primitives"][0]
        self.assertEqual(prim["x1"], 280.0)
        self.assertEqual(prim["y1"], 238.0)
        self.assertEqual(prim["x2"], 600.0)
        self.assertEqual(prim["y2"], 394.0)

    # 9. Drawing primitives validate correctly
    def test_drawing_primitives_validation(self):
        """Verify valid primitives pass and invalid primitives fail."""
        # Valid circle
        c = DrawingPrimitive(type="circle", cx=50.0, cy=50.0, r=20.0)
        self.assertEqual(c.cx, 50.0)

        # Invalid circle (missing radius)
        with self.assertRaises(ValueError):
            DrawingPrimitive(type="circle", cx=50.0, cy=50.0)

        # Invalid polygon (fewer than 3 points)
        with self.assertRaises(ValueError):
            DrawingPrimitive(type="polygon", points=[[10.0, 10.0], [20.0, 20.0]])

        # Coordinate out of [0, 100] bounds
        with self.assertRaises(ValidationError):
            DrawingPrimitive(type="line", x1=-5.0, y1=10.0, x2=50.0, y2=50.0)

    # 10. More than 12 events are rejected
    def test_more_than_12_events_rejected(self):
        """Verify AnnotationPlan enforces maximum limit of 12 events."""
        events = [
            AnnotationEvent(
                id=f"evt_{i}",
                type="highlight",
                anchor_word_index=2,
                t_start=5.43,
                t_end=6.0 + i * 0.1,
                target="r1_t7",
            )
            for i in range(13)
        ]
        with self.assertRaises(ValidationError) as ctx:
            AnnotationPlan(events=events)
        self.assertIn("at most 12", str(ctx.exception).lower())

    # 11. Manual fallback loads and validates annotations without an API call
    def test_manual_fallback_execution_without_api(self):
        """Verify --fallback mode loads annotations.manual.json and generates annotations.json."""
        output_test_path = "build/test_annotations_output.json"
        if os.path.isfile(output_test_path):
            os.remove(output_test_path)

        try:
            res = run_planner(
                background_path="inputs/background.png",
                regions_path="build/regions.json",
                free_zones_path="build/free_zones.json",
                transcript_path="build/transcript.json",
                manual_fallback_path="build/annotations.manual.json",
                output_path=output_test_path,
                fallback=True,
            )
            self.assertEqual(res["planning_mode"], "manual_fallback")
            self.assertEqual(len(res["events"]), 8)
            self.assertTrue(os.path.isfile(output_test_path))

            # Verify saved JSON
            with open(output_test_path, "r", encoding="utf-8") as f:
                saved = json.load(f)
            self.assertEqual(len(saved["events"]), 8)
            self.assertIn("resolved_bbox", saved["events"][0])

        finally:
            if os.path.isfile(output_test_path):
                os.remove(output_test_path)

    # 12. Invalid manual fallback files produce clear errors
    def test_invalid_manual_fallback_raises_error(self):
        """Verify missing or malformed manual fallback file raises clear error."""
        # Non-existent file
        with self.assertRaises(FileNotFoundError):
            run_planner(
                manual_fallback_path="build/non_existent_fallback.json",
                fallback=True,
            )

        # Malformed JSON
        malformed_path = "build/malformed_fallback.json"
        with open(malformed_path, "w", encoding="utf-8") as f:
            f.write("{invalid json...")
        try:
            with self.assertRaises(ValueError) as ctx:
                run_planner(manual_fallback_path=malformed_path, fallback=True)
            self.assertIn("Malformed JSON", str(ctx.exception))
        finally:
            if os.path.isfile(malformed_path):
                os.remove(malformed_path)

    # 13. Final JSON output is valid and contains the resolved annotations
    def test_final_json_output_structure(self):
        """Verify final JSON output schema contains all required metadata and resolved events."""
        res = run_planner(
            background_path="inputs/background.png",
            regions_path="build/regions.json",
            free_zones_path="build/free_zones.json",
            transcript_path="build/transcript.json",
            manual_fallback_path="build/annotations.manual.json",
            output_path="build/annotations.json",
            fallback=True,
        )

        self.assertIn("planning_mode", res)
        self.assertIn("image_dimensions", res)
        self.assertEqual(res["image_dimensions"], {"width": 1024, "height": 570})
        self.assertIn("transcript_metadata", res)
        self.assertEqual(res["transcript_metadata"]["word_count"], 159)
        self.assertIn("referenced_regions", res)
        self.assertIn("referenced_zones", res)
        self.assertIn("events", res)

        for evt in res["events"]:
            self.assertIn("id", evt)
            self.assertIn("type", evt)
            self.assertIn("t_start", evt)
            self.assertIn("t_end", evt)
            self.assertIn("resolved_bbox", evt)

    # 14. Gemini API mock testing and retry behavior
    @patch.dict(os.environ, {"GEMINI_API_KEY": "fake_test_key"})
    @patch("google.genai.Client")
    def test_gemini_api_planning_and_retry_success(self, mock_client_cls):
        """Verify plan_annotations_with_gemini retries on failure and returns valid plan."""
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        # Mock responses: Attempt 1 returns invalid json, Attempt 2 returns valid json
        valid_response_json = json.dumps({
            "events": [
                {
                    "id": "evt_g1",
                    "type": "highlight",
                    "anchor_word_index": 2,
                    "t_start": 5.43,
                    "t_end": 6.80,
                    "target": "r1_t7",
                }
            ]
        })

        mock_resp_1 = MagicMock()
        mock_resp_1.text = "invalid json {..."
        mock_resp_2 = MagicMock()
        mock_resp_2.text = f"```json\n{valid_response_json}\n```"

        mock_client.models.generate_content.side_effect = [mock_resp_1, mock_resp_2]

        regions_list = list(self.mock_regions.values())
        free_zones_list = list(self.mock_free_zones.values())
        transcript_data = {"words": self.mock_words}

        plan = plan_annotations_with_gemini(
            image_path="inputs/background.png",
            regions=regions_list,
            free_zones=free_zones_list,
            transcript_data=transcript_data,
            max_retries=3,
        )

        self.assertEqual(len(plan.events), 1)
        self.assertEqual(plan.events[0].id, "evt_g1")
        self.assertEqual(mock_client.models.generate_content.call_count, 2)


if __name__ == "__main__":
    unittest.main()
