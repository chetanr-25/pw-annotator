"""Tests for CLI arguments, pipeline execution, stage ordering, and intelligent caching."""

import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from src.cli import main
from src.pipeline import (
    CACHE_MANIFEST_PATH,
    PipelineRunner,
    compute_sha256,
    load_manifest,
    run_render_only,
    save_manifest,
    validate_image_analysis_cache,
    validate_planner_cache,
    validate_resolved_cache,
    validate_transcript_cache,
    validate_video_cache,
)


class TestCLI(unittest.TestCase):
    """Test suite for CLI argument parsing and error handling."""

    @patch("src.pipeline.PipelineRunner.run")
    def test_cli_run_command_defaults(self, mock_run):
        """Verify CLI 'run' parses default arguments correctly."""
        mock_run.return_value = {"status": "success"}
        ret = main(["run"])
        self.assertEqual(ret, 0)
        self.assertTrue(mock_run.called)

    @patch("src.pipeline.PipelineRunner.run")
    def test_cli_run_command_custom_args(self, mock_run):
        """Verify CLI 'run' parses all custom flags."""
        mock_run.return_value = {"status": "success"}
        ret = main([
            "run",
            "--image", "inputs/background.png",
            "--audio", "inputs/audio.mpeg",
            "--out", "output/custom.mp4",
            "--fps", "24",
            "--sync-offset", "0.45",
            "--fallback",
            "--force",
            "--model", "gemini-2.0-flash",
        ])
        self.assertEqual(ret, 0)

    @patch("src.pipeline.run_render_only")
    def test_cli_render_only_command(self, mock_render_only):
        """Verify CLI 'render-only' parses arguments and dispatches."""
        mock_render_only.return_value = {"status": "success"}
        ret = main(["render-only", "--out", "output/test.mp4", "--fps", "25"])
        self.assertEqual(ret, 0)
        self.assertTrue(mock_render_only.called)

    def test_cli_missing_command_raises(self):
        """Verify that running CLI without a command exits with error."""
        with self.assertRaises(SystemExit):
            main([])


class TestIntelligentCaching(unittest.TestCase):
    """Test suite for cache validation, reuse, and invalidation rules."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.mock_manifest_path = os.path.join(self.temp_dir, "cache_manifest.json")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_compute_sha256(self):
        """Verify SHA-256 calculation on known content."""
        test_file = os.path.join(self.temp_dir, "sample.txt")
        with open(test_file, "w") as f:
            f.write("hello pw-annotator")
        h1 = compute_sha256(test_file)
        self.assertEqual(len(h1), 64)

        # Non-existent file returns empty string
        self.assertEqual(compute_sha256("non_existent_file.txt"), "")

    def test_manifest_load_and_save(self):
        """Verify manifest serialization and loading."""
        sample_data = {
            "inputs": {"image_sha256": "abc"},
            "config": {"fps": 30},
            "stages": {"transcribe": {"status": "cached"}},
        }
        save_manifest(sample_data, self.mock_manifest_path)
        loaded = load_manifest(self.mock_manifest_path)
        self.assertEqual(loaded["inputs"]["image_sha256"], "abc")
        self.assertEqual(loaded["config"]["fps"], 30)

    def test_content_validator_functions(self):
        """Verify content validators catch malformed or empty cache files."""
        # Malformed transcript
        bad_json = os.path.join(self.temp_dir, "bad.json")
        with open(bad_json, "w") as f:
            f.write("{invalid json")
        self.assertFalse(validate_transcript_cache(bad_json))
        self.assertFalse(validate_planner_cache(bad_json))
        self.assertFalse(validate_resolved_cache(bad_json))

        # Valid minimal transcript
        good_trans = os.path.join(self.temp_dir, "good_trans.json")
        with open(good_trans, "w") as f:
            json.dump({"words": [{"word": "test", "start": 0.0, "end": 1.0}], "segments": []}, f)
        self.assertTrue(validate_transcript_cache(good_trans))

    @patch("src.pipeline.transcribe_audio")
    @patch("src.pipeline.analyze_image")
    @patch("src.pipeline.run_planner")
    @patch("src.pipeline.resolve_and_validate")
    @patch("src.pipeline.render_video")
    @patch("src.pipeline.save_manifest")
    def test_pipeline_execution_stage_order(
        self, mock_save, mock_render, mock_validate, mock_planner, mock_analyze, mock_transcribe
    ):
        """Verify pipeline stages execute in strictly required chronological order."""
        call_order = []

        mock_transcribe.side_effect = lambda **kw: call_order.append("transcribe")
        mock_analyze.side_effect = lambda **kw: (call_order.append("analyze"), ([], [], []))[1]
        mock_planner.side_effect = lambda **kw: call_order.append("planner")
        mock_validate.side_effect = lambda **kw: (call_order.append("validate"), {"validated_event_count": 1})[1]
        mock_render.side_effect = lambda **kw: call_order.append("render")

        runner = PipelineRunner(
            image_path="inputs/background.png",
            audio_path="inputs/audio.mpeg",
            output_path=os.path.join(self.temp_dir, "out.mp4"),
            force=True,  # Force all stages to run
        )

        # Mock existence of intermediate artifacts created by stages
        with patch("os.path.isfile", return_value=True), \
             patch("builtins.open", unittest.mock.mock_open(read_data='{"events": [{"id":"e1","type":"tick","t_start":1,"t_end":2,"target":"r1","bbox":[0,0,10,10]}], "words": [{"word":"w"}], "segments": []}')):
            runner.run()

        expected_order = ["transcribe", "analyze", "planner", "validate", "render"]
        self.assertEqual(call_order, expected_order)

    @patch("src.pipeline.render_video")
    def test_render_only_validates_and_executes(self, mock_render):
        """Verify run_render_only runs without invoking previous pipeline stages."""
        test_resolved = os.path.join(self.temp_dir, "annotations.resolved.json")
        with open(test_resolved, "w") as f:
            json.dump({
                "events": [
                    {
                        "id": "evt_test",
                        "type": "tick",
                        "t_start": 65.5,
                        "t_end": 67.0,
                        "target": "r4",
                        "bbox": [23.0, 195.0, 159.0, 233.0],
                    }
                ]
            }, f)

        res = run_render_only(
            resolved_path=test_resolved,
            output_path=os.path.join(self.temp_dir, "final.mp4"),
            image_path="inputs/background.png",
            audio_path="inputs/audio.mpeg",
            fps=30,
        )
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["event_count"], 1)
        self.assertTrue(mock_render.called)

    def test_render_only_rejects_inverted_timing(self):
        """Verify run_render_only raises ValueError when t_start > t_end."""
        bad_timing_file = os.path.join(self.temp_dir, "bad_timing.json")
        with open(bad_timing_file, "w") as f:
            json.dump({
                "events": [
                    {
                        "id": "evt_inverted",
                        "type": "tick",
                        "t_start": 67.0,
                        "t_end": 65.0,  # t_start > t_end
                        "target": "r4",
                        "bbox": [23.0, 195.0, 159.0, 233.0],
                    }
                ]
            }, f)

        with self.assertRaises(ValueError) as ctx:
            run_render_only(
                resolved_path=bad_timing_file,
                output_path=os.path.join(self.temp_dir, "out.mp4"),
                image_path="inputs/background.png",
                audio_path="inputs/audio.mpeg",
            )
        self.assertIn("t_start", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
