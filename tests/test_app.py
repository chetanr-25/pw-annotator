"""Unit tests for Streamlit application components and validation logic."""

import json
import os
import unittest

from app import ensure_temp_dir, validate_json_string


class TestStreamlitApp(unittest.TestCase):
    """Test suite for Streamlit web application helpers and validation."""

    def test_ensure_temp_dir(self):
        """Verify temporary upload directory is created and returned."""
        d = ensure_temp_dir()
        self.assertTrue(os.path.isdir(d))
        self.assertEqual(d, "build/temp_uploads")

    def test_validate_json_string_valid(self):
        """Verify valid JSON string passes schema validation."""
        valid_json = json.dumps({
            "events": [
                {
                    "id": "evt_app_1",
                    "type": "highlight",
                    "t_start": 3.03,
                    "t_end": 8.31,
                    "target": "r1",
                    "bbox": [23.0, 49.0, 717.0, 92.0],
                },
                {
                    "id": "evt_app_2",
                    "type": "write",
                    "t_start": 16.77,
                    "t_end": 24.50,
                    "zone": "free_1",
                    "text": "d = 5",
                    "local_position": [10.0, 10.0],
                    "bbox": [240.0, 199.0, 676.0, 232.0],
                },
            ]
        })
        is_valid, err_msg, data = validate_json_string(valid_json)
        self.assertTrue(is_valid)
        self.assertIsNone(err_msg)
        self.assertEqual(len(data["events"]), 2)

    def test_validate_json_string_syntax_error(self):
        """Verify malformed JSON reports syntax error clearly."""
        broken_json = '{"events": [ { "id": "unclosed"...'
        is_valid, err_msg, data = validate_json_string(broken_json)
        self.assertFalse(is_valid)
        self.assertIn("JSON Syntax Error", err_msg)
        self.assertIsNone(data)

    def test_validate_json_string_empty_events(self):
        """Verify JSON with 0 events is rejected."""
        empty_events = json.dumps({"events": []})
        is_valid, err_msg, data = validate_json_string(empty_events)
        self.assertFalse(is_valid)
        self.assertIn("0 events", err_msg)

    def test_validate_json_string_timing_error(self):
        """Verify JSON with t_start > t_end is caught with clear timing error."""
        inverted_timing = json.dumps({
            "events": [
                {
                    "id": "evt_bad_time",
                    "type": "tick",
                    "t_start": 67.5,
                    "t_end": 65.0,  # Inverted
                    "target": "r4",
                    "bbox": [23.0, 195.0, 159.0, 233.0],
                }
            ]
        })
        is_valid, err_msg, data = validate_json_string(inverted_timing)
        self.assertFalse(is_valid)
        self.assertIn("Timing Error", err_msg)


if __name__ == "__main__":
    unittest.main()
