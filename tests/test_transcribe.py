"""Unit tests for the audio transcription module (src/transcribe.py)."""

import json
import os
import unittest
import wave

from src.transcribe import (
    convert_audio_to_wav,
    get_audio_duration,
    validate_transcript,
)


class TestTranscribe(unittest.TestCase):
    """Test suite for audio transcription preprocessing, schema, and validation."""

    def test_audio_conversion_duration(self):
        """Verify FFmpeg preprocessing converts audio to 16kHz mono WAV with exact duration."""
        input_path = "inputs/audio.mpeg"
        temp_wav = "build/audio_16k_mono.wav"

        orig_dur = get_audio_duration(input_path)
        proc_dur = convert_audio_to_wav(input_path, temp_wav, sample_rate=16000)

        self.assertTrue(os.path.isfile(temp_wav), "Processed WAV file was not created.")
        self.assertLess(abs(orig_dur - proc_dur), 0.1, f"Duration mismatch: {orig_dur} vs {proc_dur}")

        with wave.open(temp_wav, "rb") as wf:
            self.assertEqual(wf.getframerate(), 16000, "Sample rate must be 16000 Hz.")
            self.assertEqual(wf.getnchannels(), 1, "Audio must be mono (1 channel).")
            self.assertEqual(wf.getsampwidth(), 2, "Sample width must be 16-bit (2 bytes).")

    def test_transcript_json_schema(self):
        """Verify build/transcript.json exists and conforms to required schema."""
        transcript_path = "build/transcript.json"
        self.assertTrue(os.path.isfile(transcript_path), "build/transcript.json does not exist.")

        with open(transcript_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.assertIn("language", data, "Missing 'language' key in transcript.json")
        self.assertIn("duration", data, "Missing 'duration' key in transcript.json")
        self.assertIn("segments", data, "Missing 'segments' key in transcript.json")
        self.assertIn("words", data, "Missing 'words' key in transcript.json")

        self.assertIn(data["language"], ["en", "hi"], f"Unexpected language: {data['language']}")
        self.assertGreater(data["duration"], 70.0, f"Duration should be ~70.81s, got {data['duration']}")
        self.assertGreaterEqual(len(data["segments"]), 5, f"Expected multiple segments, got {len(data['segments'])}")
        self.assertGreaterEqual(len(data["words"]), 100, f"Expected >100 words, got {len(data['words'])}")

    def test_word_timestamps_validity(self):
        """Verify all word timestamps are non-negative, chronological, and within bounds."""
        transcript_path = "build/transcript.json"
        with open(transcript_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        words = data["words"]
        duration = data["duration"]

        prev_end = 0.0
        for idx, w in enumerate(words):
            self.assertTrue("word" in w and len(w["word"]) > 0, f"Empty word at index {idx}")
            self.assertTrue("start" in w and "end" in w, f"Missing start/end at index {idx}")

            start = w["start"]
            end = w["end"]

            self.assertGreaterEqual(start, 0.0, f"Negative start time at word {idx}: {start}")
            self.assertGreaterEqual(end, 0.0, f"Negative end time at word {idx}: {end}")
            self.assertLessEqual(start, end, f"Inverted timestamps at word {idx}: start {start} > end {end}")
            self.assertLessEqual(end, duration + 0.5, f"Word {idx} exceeds audio duration: {end} > {duration}")

            # Ensure no severe backward time leaps
            self.assertGreaterEqual(
                start, prev_end - 0.5,
                f"Severe non-chronological regression at word {idx}: {start} < {prev_end}"
            )
            prev_end = max(prev_end, end)

    def test_transcription_coverage_not_truncated(self):
        """Verify transcription does not fail early (e.g. truncated at 9s)."""
        transcript_path = "build/transcript.json"
        with open(transcript_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        words = data["words"]
        duration = data["duration"]

        final_word_ts = words[-1]["end"]
        coverage_pct = (final_word_ts / duration) * 100.0

        # Ensure coverage is > 90% of audio duration
        self.assertGreater(final_word_ts, 60.0, f"Final word timestamp too early: {final_word_ts:.2f}s")
        self.assertGreater(coverage_pct, 90.0, f"Speech coverage too low: {coverage_pct:.1f}%")

    def test_validate_transcript_raises_on_invalid_data(self):
        """Verify validate_transcript correctly raises errors on invalid timestamps."""
        # Negative timestamp
        with self.assertRaises(ValueError):
            validate_transcript([{"start": 0, "end": 1}], [{"word": "test", "start": -1.0, "end": 1.0}], 10.0)

        # Inverted timestamps
        with self.assertRaises(ValueError):
            validate_transcript([{"start": 0, "end": 1}], [{"word": "test", "start": 5.0, "end": 2.0}], 10.0)

        # Suspiciously short coverage
        with self.assertRaises(RuntimeError):
            validate_transcript([{"start": 0, "end": 5}], [{"word": "test", "start": 0.0, "end": 5.0}], 70.0)


if __name__ == "__main__":
    unittest.main()
