"""Regression and timeline synchronization tests for Phase 6.

Validates that:
1. Option C (or any final answer) is never marked, ticked, or visible early.
2. Event order strictly matches the 9-step pedagogical sequence.
3. Writing events reveal progressively over their full spoken phrase without premature truncation.
4. Resolved annotations align with transcript word timestamps.
"""

import json
import os
import unittest

from src.render import frame
from src.schema import AnnotationPlan


class TestAudioTimelineSync(unittest.TestCase):
    """Test suite ensuring accurate audio-visual synchronization."""

    @classmethod
    def setUpClass(cls):
        cls.resolved_path = "build/annotations.resolved.json"
        cls.transcript_path = "build/transcript.json"

        with open(cls.resolved_path, "r", encoding="utf-8") as f:
            cls.resolved_data = json.load(f)

        with open(cls.transcript_path, "r", encoding="utf-8") as f:
            cls.transcript_data = json.load(f)

        cls.plan = AnnotationPlan.from_data(cls.resolved_data)

    def test_option_c_never_revealed_early(self):
        """Verify that Option C (r4) is never active or visible before t = 65.0s."""
        # Check event start times
        for ev in self.plan.events:
            if ev.target == "r4" or "Option (C)" in str(ev.text) or ev.type == "tick":
                self.assertGreaterEqual(
                    ev.t_start,
                    65.0,
                    f"Option C event [{ev.id}] starts at t={ev.t_start:.2f}s, which is before t=65.0s!",
                )

        # Check visual rendering at key early milestones
        # At t=5.0s (question reading), t=20.0s (formula), t=40.0s (substitution), t=55.0s (calculation)
        # Option C bounding box in original coordinates: [23, 195, 159, 233]
        # In a blank canvas, let's verify no strokes exist on Option C before 65.0s
        import numpy as np

        canvas = np.full((570, 1024, 3), 255, dtype=np.uint8)

        # At t = 64.0s (right after answer is calculated, before option C is announced)
        rendered_at_64s = frame(64.0, self.plan.events, canvas)
        # Crop Option C area
        crop_opt_c = rendered_at_64s[195:233, 23:159]
        # Bounding box should remain pristine white (255)
        self.assertTrue(
            np.all(crop_opt_c == 255),
            "Option C area has non-white pixels at t=64.0s before teacher announces it!",
        )

        # At t = 67.0s (after option C announced), Option C must have drawn strokes
        rendered_at_67s = frame(67.0, self.plan.events, canvas)
        crop_opt_c_drawn = rendered_at_67s[195:233, 23:159]
        self.assertFalse(
            np.all(crop_opt_c_drawn == 255),
            "Option C area should have drawn tick pixels at t=67.0s!",
        )

    def test_pedagogical_sequence_monotonicity(self):
        """Verify events follow chronological teaching sequence."""
        start_times = [ev.t_start for ev in self.plan.events]
        self.assertEqual(
            start_times,
            sorted(start_times),
            f"Event start times must be monotonically non-decreasing: {start_times}",
        )

    def test_writing_durations_not_prematurely_truncated(self):
        """Verify formula and substitution writing events are not truncated to < 4 seconds."""
        # Previously formula ended in 2-3s; now it should cover the spoken speech
        formula_ev = next(ev for ev in self.plan.events if "x₂" in (ev.text or ""))
        self.assertGreaterEqual(
            formula_ev.t_end - formula_ev.t_start,
            5.0,
            f"Formula duration ({formula_ev.t_end - formula_ev.t_start:.2f}s) is too short to match speech!",
        )

        subst_ev = next(ev for ev in self.plan.events if "4 - 1" in (ev.text or ""))
        self.assertGreaterEqual(
            subst_ev.t_end - subst_ev.t_start,
            6.0,
            f"Substitution duration ({subst_ev.t_end - subst_ev.t_start:.2f}s) is too short to match speech!",
        )

    def test_anchor_word_synchronization(self):
        """Verify each event's original_t_start corresponds to its transcript anchor word."""
        words = self.transcript_data["words"]
        for ev in self.plan.events:
            anchor_idx = ev.anchor_word_index
            if anchor_idx is not None and anchor_idx < len(words):
                w_start = words[anchor_idx]["start"]
                # original_t_start should match word start timestamp within 0.1s
                self.assertAlmostEqual(
                    ev.original_t_start,
                    w_start,
                    delta=0.1,
                    msg=f"Event {ev.id} original_t_start ({ev.original_t_start}) does not match word '{words[anchor_idx]['word']}' ({w_start})",
                )


if __name__ == "__main__":
    unittest.main()
