"""Unit tests for image analysis, OCR hierarchy, and free-zone detection."""

import json
import os
import unittest
import cv2
import numpy as np

from src.analyze_image import (
    DEFAULT_LOGO_BBOX,
    apply_manual_overrides,
    detect_free_zones,
    filter_and_group_ocr,
)


class TestAnalyzeImage(unittest.TestCase):
    """Test suite for image analysis and spatial free-zone detection."""

    @classmethod
    def setUpClass(cls):
        cls.image_path = "inputs/background.png"
        cls.regions_path = "build/regions.json"
        cls.free_zones_path = "build/free_zones.json"
        cls.overlay_path = "build/debug_overlay.png"

    def test_image_loading_and_dimensions(self):
        """Verify the background image loads with expected 1024x570 dimensions."""
        img = cv2.imread(self.image_path)
        self.assertIsNotNone(img, "Failed to load inputs/background.png")
        h, w, c = img.shape
        self.assertEqual(w, 1024, "Image width must be 1024")
        self.assertEqual(h, 570, "Image height must be 570")
        self.assertEqual(c, 3, "Image must have 3 color channels")

    def test_regions_json_structure_and_ids(self):
        """Verify build/regions.json has unique IDs, valid bboxes, and line/token structure."""
        self.assertTrue(os.path.isfile(self.regions_path), "build/regions.json missing")

        with open(self.regions_path, "r", encoding="utf-8") as f:
            regions = json.load(f)

        self.assertGreater(len(regions), 0, "Regions list should not be empty")

        seen_ids = set()
        lines = {}
        tokens = []

        for r in regions:
            # Check unique ID
            rid = r["id"]
            self.assertNotIn(rid, seen_ids, f"Duplicate region ID found: {rid}")
            seen_ids.add(rid)

            # Check bbox
            bbox = r["bbox"]
            self.assertEqual(len(bbox), 4, f"Bbox must have 4 elements: {bbox}")
            x1, y1, x2, y2 = bbox
            self.assertGreaterEqual(x1, 0.0, f"x1 must be >= 0: {x1}")
            self.assertGreaterEqual(y1, 0.0, f"y1 must be >= 0: {y1}")
            self.assertLessEqual(x2, 1024.0, f"x2 must be <= 1024: {x2}")
            self.assertLessEqual(y2, 570.0, f"y2 must be <= 570: {y2}")
            self.assertLess(x1, x2, f"x1 ({x1}) must be < x2 ({x2})")
            self.assertLess(y1, y2, f"y1 ({y1}) must be < y2 ({y2})")

            # Check levels
            level = r["level"]
            self.assertIn(level, ["line", "token"])
            if level == "line":
                lines[rid] = r
            else:
                tokens.append(r)

        # We expect exactly 5 lines (Question + 4 options)
        self.assertEqual(len(lines), 5, f"Expected 5 line regions, got {len(lines)}")
        self.assertGreaterEqual(len(tokens), 15, f"Expected at least 15 tokens, got {len(tokens)}")

        # Check parent-child relationships
        for t in tokens:
            self.assertIn("parent_id", t, f"Token {t['id']} missing parent_id")
            parent_id = t["parent_id"]
            self.assertIn(parent_id, lines, f"Token {t['id']} has invalid parent {parent_id}")
            parent = lines[parent_id]
            # Token x-bounds should be within parent x-bounds (with 2px tolerance)
            self.assertGreaterEqual(t["bbox"][0], parent["bbox"][0] - 2.0)
            self.assertLessEqual(t["bbox"][2], parent["bbox"][2] + 2.0)

    def test_manual_override_behavior(self):
        """Verify replacement of existing IDs and addition of new IDs without duplicates."""
        mock_lines = [
            {"id": "r1", "text": "Original Line", "bbox": [10, 10, 100, 30], "level": "line", "confidence": 0.9}
        ]
        mock_tokens = [
            {"id": "r1_t1", "parent_id": "r1", "text": "Original", "bbox": [10, 10, 50, 30], "level": "token", "confidence": 0.9}
        ]

        # Case 1: Non-existent override file returns original regions unchanged
        l1, t1 = apply_manual_overrides(mock_lines, mock_tokens, "inputs/non_existent.json")
        self.assertEqual(l1[0]["text"], "Original Line")

        # Case 2: Replace r1 and add r2
        temp_override_path = "build/test_override.json"
        override_data = {
            "lines": [
                {"id": "r1", "text": "Replaced Line", "bbox": [15, 12, 105, 32], "level": "line", "confidence": 1.0},
                {"id": "r2", "text": "Added Line", "bbox": [10, 50, 100, 70], "level": "line", "confidence": 1.0}
            ],
            "tokens": [
                {"id": "r1_t1", "parent_id": "r1", "text": "Replaced", "bbox": [15, 12, 55, 32], "level": "token", "confidence": 1.0}
            ]
        }
        with open(temp_override_path, "w", encoding="utf-8") as f:
            json.dump(override_data, f)

        try:
            merged_lines, merged_tokens = apply_manual_overrides(mock_lines, mock_tokens, temp_override_path)
            lines_by_id = {l["id"]: l for l in merged_lines}
            self.assertEqual(len(merged_lines), 2)
            self.assertEqual(lines_by_id["r1"]["text"], "Replaced Line")
            self.assertEqual(lines_by_id["r2"]["text"], "Added Line")
            self.assertEqual(merged_tokens[0]["text"], "Replaced")
        finally:
            if os.path.isfile(temp_override_path):
                os.remove(temp_override_path)

    def test_free_zones_properties(self):
        """Verify free zones are bounded, non-overlapping with text/logo, and sorted by area."""
        self.assertTrue(os.path.isfile(self.free_zones_path), "build/free_zones.json missing")

        with open(self.free_zones_path, "r", encoding="utf-8") as f:
            free_zones = json.load(f)

        self.assertGreaterEqual(len(free_zones), 2, "Expected at least 2 free zones")

        # Check descending area order
        areas = [z["area"] for z in free_zones]
        self.assertEqual(areas, sorted(areas, reverse=True), "Free zones must be sorted by descending area")

        for z in free_zones:
            self.assertIn("id", z)
            self.assertIn("bbox", z)
            self.assertIn("area", z)
            self.assertIn("hint", z)

            x1, y1, x2, y2 = z["bbox"]
            self.assertGreaterEqual(x1, 0.0)
            self.assertGreaterEqual(y1, 0.0)
            self.assertLessEqual(x2, 1024.0)
            self.assertLessEqual(y2, 570.0)
            self.assertGreater(z["area"], 10000, "Free zones should be large enough to be useful")

            # Check that no free zone overlaps the logo no-go zone
            lx1, ly1, lx2, ly2 = DEFAULT_LOGO_BBOX
            overlap_x = max(0.0, min(x2, lx2) - max(x1, lx1))
            overlap_y = max(0.0, min(y2, ly2) - max(y1, ly1))
            self.assertEqual(overlap_x * overlap_y, 0.0, f"Free zone {z['id']} overlaps logo no-go zone!")

    def test_free_zones_overlap_metadata(self):
        """Verify free zones calculate and report correct intersection, containment, and alternative metadata."""
        self.assertTrue(os.path.isfile(self.free_zones_path), "build/free_zones.json missing")

        with open(self.free_zones_path, "r", encoding="utf-8") as f:
            free_zones = json.load(f)

        zones_by_id = {z["id"]: z for z in free_zones}
        self.assertIn("free_1", zones_by_id)
        self.assertIn("free_2", zones_by_id)
        self.assertIn("free_3", zones_by_id)

        for z in free_zones:
            self.assertTrue(z.get("is_alternative_workspace"), f"Zone {z['id']} must be marked as alternative")
            self.assertIn("usage_rule", z)
            self.assertIn("overlaps_with", z)
            self.assertIn("compatible_with", z)
            self.assertIsInstance(z["overlaps_with"], list)
            self.assertIsInstance(z["compatible_with"], list)

        # Check free_1 and free_2 mutual overlap
        f1 = zones_by_id["free_1"]
        f1_overlaps = {o["zone_id"]: o for o in f1["overlaps_with"]}
        self.assertIn("free_2", f1_overlaps, "free_1 must report overlap with free_2")
        f1_with_f2 = f1_overlaps["free_2"]
        self.assertEqual(f1_with_f2["relationship"], "partial_overlap")
        self.assertGreater(f1_with_f2["overlap_area"], 150000)
        self.assertAlmostEqual(f1_with_f2["overlap_pct_self"], 62.82, delta=1.0)
        self.assertIn("free_3", f1["compatible_with"], "free_1 and free_3 must be compatible (0% overlap)")

        # Check free_3 containment inside free_2
        f3 = zones_by_id["free_3"]
        f3_overlaps = {o["zone_id"]: o for o in f3["overlaps_with"]}
        self.assertIn("free_2", f3_overlaps, "free_3 must report overlap with free_2")
        f3_with_f2 = f3_overlaps["free_2"]
        self.assertEqual(f3_with_f2["relationship"], "subset", "free_3 must be identified as subset of free_2")
        self.assertEqual(f3_with_f2["overlap_pct_self"], 100.0, "free_3 is 100% contained in free_2")
        self.assertEqual(f3_with_f2["overlap_area"], f3["area"])
        self.assertIn("free_1", f3["compatible_with"], "free_3 and free_1 must be compatible (0% overlap)")

        # Check free_2 superset of free_3
        f2 = zones_by_id["free_2"]
        f2_overlaps = {o["zone_id"]: o for o in f2["overlaps_with"]}
        self.assertIn("free_3", f2_overlaps, "free_2 must report overlap with free_3")
        f2_with_f3 = f2_overlaps["free_3"]
        self.assertEqual(f2_with_f3["relationship"], "superset", "free_2 must be identified as superset of free_3")
        self.assertEqual(f2_with_f3["overlap_area"], f3["area"])
        self.assertEqual(f2["compatible_with"], [], "free_2 overlaps with all other candidate zones")

    def test_debug_overlay_created_and_valid(self):
        """Verify debug overlay exists with original image dimensions."""
        self.assertTrue(os.path.isfile(self.overlay_path), "build/debug_overlay.png missing")
        img = cv2.imread(self.overlay_path)
        self.assertIsNotNone(img)
        h, w, _ = img.shape
        self.assertEqual((w, h), (1024, 570), "Overlay dimensions must match original 1024x570")

    def test_inputs_regions_override_validity(self):
        """Verify inputs/regions_override.json exists and preserves 5 reviewed lines and 23 tokens."""
        override_file = "inputs/regions_override.json"
        self.assertTrue(os.path.isfile(override_file), "inputs/regions_override.json must exist")
        with open(override_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.assertIn("lines", data)
        self.assertIn("tokens", data)
        self.assertEqual(len(data["lines"]), 5, "Override must define 5 lines")
        self.assertEqual(len(data["tokens"]), 23, "Override must define 23 tokens")

        line_ids = [l["id"] for l in data["lines"]]
        self.assertEqual(line_ids, ["r1", "r2", "r3", "r4", "r5"])

        # Check all tokens reference valid parent lines
        for t in data["tokens"]:
            self.assertIn(t["parent_id"], line_ids)


if __name__ == "__main__":
    unittest.main()
