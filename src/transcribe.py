"""Audio transcription module for PW-Annotator using faster-whisper.

Transcribes spoken teacher narration to text with word-level timestamps,
validates chronological constraints, and outputs structured JSON.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import wave
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from faster_whisper import WhisperModel


def convert_audio_to_wav(
    input_path: str,
    output_wav_path: str,
    sample_rate: int = 16000,
) -> float:
    """Preprocess audio using FFmpeg to 16kHz mono 16-bit PCM WAV.

    Returns the duration of the processed audio in seconds.
    """
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input audio file not found: {input_path}")

    os.makedirs(os.path.dirname(os.path.abspath(output_wav_path)), exist_ok=True)

    cmd = [
        "ffmpeg",
        "-y",
        "-i", input_path,
        "-ar", str(sample_rate),
        "-ac", "1",
        "-c:a", "pcm_s16le",
        output_wav_path,
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg audio preprocessing failed:\n{result.stderr}")

    # Measure exact duration of the output WAV
    with wave.open(output_wav_path, "rb") as wf:
        n_frames = wf.getnframes()
        sr = wf.getframerate()
        duration = float(n_frames) / float(sr)

    return duration


def get_audio_duration(audio_path: str) -> float:
    """Get the duration of an audio file using ffprobe."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        audio_path,
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode == 0 and result.stdout.strip():
        return float(result.stdout.strip())
    raise RuntimeError(f"Could not determine audio duration for: {audio_path}")


def load_wav_as_float32(wav_path: str) -> Tuple[np.ndarray, int]:
    """Load a 16-bit PCM WAV into a float32 NumPy array normalized to [-1.0, 1.0]."""
    with wave.open(wav_path, "rb") as wf:
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw_bytes = wf.readframes(n_frames)
        audio = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    return audio, sample_rate


def validate_transcript(
    segments: List[Dict[str, Any]],
    words: List[Dict[str, Any]],
    audio_duration: float,
) -> Dict[str, Any]:
    """Validate chronological ordering, bounds, and consistency of timestamps."""
    if not segments:
        raise ValueError("Transcription produced zero segments — no speech detected.")
    if not words:
        raise ValueError("Transcription produced zero words with timestamps.")

    # Validate words
    prev_end = 0.0
    for idx, w in enumerate(words):
        word_text = w.get("word", "")
        start = w.get("start")
        end = w.get("end")

        if start is None or end is None:
            raise ValueError(f"Word '{word_text}' at index {idx} has missing timestamps.")
        if start < 0 or end < 0:
            raise ValueError(f"Word '{word_text}' at index {idx} has negative timestamp: [{start}, {end}].")
        if end < start:
            raise ValueError(f"Word '{word_text}' at index {idx} has end ({end}) < start ({start}).")
        if start > audio_duration + 0.5 or end > audio_duration + 0.5:
            raise ValueError(
                f"Word '{word_text}' at index {idx} exceeds audio duration ({audio_duration}s): [{start}, {end}]."
            )
        # Note: Whisper may occasionally produce slight overlap or zero-duration gap;
        # ensure monotonic ordering
        if start < prev_end - 0.5:
            # Major non-chronological regression
            raise ValueError(
                f"Non-chronological word at index {idx} ('{word_text}'): start {start:.2f} < prev_end {prev_end:.2f}."
            )
        prev_end = max(prev_end, end)

    # Validate segments
    for idx, seg in enumerate(segments):
        start = seg.get("start", 0.0)
        end = seg.get("end", 0.0)
        if start < 0 or end < 0:
            raise ValueError(f"Segment {idx} has negative timestamps: [{start}, {end}].")
        if end < start:
            raise ValueError(f"Segment {idx} has end ({end}) < start ({start}).")

    final_word_ts = words[-1]["end"]
    coverage_pct = (final_word_ts / audio_duration) * 100.0

    # Ensure coverage is not suspiciously short (e.g. failing at 9s for 70s audio)
    if audio_duration > 30.0 and final_word_ts < (audio_duration * 0.5):
        raise RuntimeError(
            f"Suspiciously short transcription coverage: final word at {final_word_ts:.2f}s "
            f"for audio of duration {audio_duration:.2f}s ({coverage_pct:.1f}%)."
        )

    return {
        "final_word_timestamp": final_word_ts,
        "coverage_percentage": coverage_pct,
        "silence_tail_seconds": max(0.0, audio_duration - final_word_ts),
    }


def format_timestamp_ms(seconds: float) -> str:
    """Format seconds into [MM:SS.mmm]."""
    minutes = int(seconds // 60)
    secs = seconds % 60
    return f"[{minutes:02d}:{secs:06.3f}]"


def transcribe_audio(
    input_path: str,
    output_json_path: str = "build/transcript.json",
    temp_wav_path: str = "build/audio_16k_mono.wav",
    model_size: str = "small",
    compute_type: str = "int8",
    device: str = "cpu",
    language: Optional[str] = None,
    compare_hindi: bool = False,
) -> Dict[str, Any]:
    """Complete audio transcription pipeline."""
    # 1. Preprocess audio
    orig_duration = get_audio_duration(input_path)
    processed_duration = convert_audio_to_wav(input_path, temp_wav_path, sample_rate=16000)

    # Check duration consistency
    duration_diff = abs(orig_duration - processed_duration)
    if duration_diff > 0.1:
        raise RuntimeError(
            f"Audio duration mismatch after conversion: original {orig_duration:.2f}s "
            f"vs processed {processed_duration:.2f}s (diff: {duration_diff:.2f}s)"
        )

    # 2. Load audio array
    audio_data, _ = load_wav_as_float32(temp_wav_path)

    # 3. Initialize Whisper model
    model = WhisperModel(model_size, device=device, compute_type=compute_type)

    # 4. Transcribe with word timestamps & VAD filter
    segments_gen, info = model.transcribe(
        audio_data,
        language=language,
        word_timestamps=True,
        vad_filter=True,
    )

    detected_lang = info.language
    lang_prob = info.language_probability

    # Collect segments and words verbatim
    segments_list = []
    words_list = []

    for seg in segments_gen:
        segments_list.append({
            "start": round(seg.start, 3),
            "end": round(seg.end, 3),
            "text": seg.text.strip(),
        })
        if seg.words:
            for w in seg.words:
                cleaned_word = w.word.strip()
                if cleaned_word and w.start is not None and w.end is not None:
                    words_list.append({
                        "word": cleaned_word,
                        "start": round(w.start, 3),
                        "end": round(w.end, 3),
                    })

    # 5. Timestamp validation
    stats = validate_transcript(segments_list, words_list, processed_duration)

    # 6. Build output data structure
    transcript_data = {
        "language": detected_lang,
        "language_probability": round(lang_prob, 4),
        "duration": round(processed_duration, 2),
        "segments": segments_list,
        "words": words_list,
    }

    # Save to JSON
    os.makedirs(os.path.dirname(os.path.abspath(output_json_path)), exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(transcript_data, f, indent=2, ensure_ascii=False)

    return transcript_data, stats, model_size, compute_type


def main(args: Optional[List[str]] = None) -> int:
    """CLI entry point for transcribe.py."""
    parser = argparse.ArgumentParser(
        prog="pw-annotator.transcribe",
        description="Transcribe teacher narration audio with word-level timestamps.",
    )
    parser.add_argument(
        "audio",
        nargs="?",
        default="inputs/audio.mpeg",
        help="Path to input audio file (default: inputs/audio.mpeg)",
    )
    parser.add_argument(
        "--out",
        default="build/transcript.json",
        help="Path to output transcript JSON (default: build/transcript.json)",
    )
    parser.add_argument(
        "--temp-wav",
        default="build/audio_16k_mono.wav",
        help="Path for temporary 16kHz mono WAV (default: build/audio_16k_mono.wav)",
    )
    parser.add_argument(
        "--model",
        default="small",
        help="Whisper model size (default: small)",
    )
    parser.add_argument(
        "--compute-type",
        default="int8",
        help="Compute quantization type (default: int8)",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Forced language code (e.g. en, hi). Default: auto-detect",
    )

    parsed = parser.parse_args(args)

    try:
        data, stats, model_size, compute_type = transcribe_audio(
            input_path=parsed.audio,
            output_json_path=parsed.out,
            temp_wav_path=parsed.temp_wav,
            model_size=parsed.model,
            compute_type=parsed.compute_type,
            language=parsed.language,
        )

        duration = data["duration"]
        lang = data["language"]
        lang_prob = data["language_probability"]
        segments = data["segments"]
        words = data["words"]
        final_word_ts = stats["final_word_timestamp"]
        coverage = stats["coverage_percentage"]
        silence_tail = stats["silence_tail_seconds"]

        # Terminal Output per User Specification
        print("=" * 70)
        print("PW-Annotator: Full Audio Transcription Complete")
        print("=" * 70)
        print(f"1. Audio Duration:             {duration:.2f} seconds")
        print(f"2. Detected Language:          {lang} (Probability: {lang_prob:.4f})")
        print(f"3. Model & Compute Type:       {model_size} ({compute_type} on CPU)")
        print(f"4. Number of Segments:         {len(segments)}")
        print(f"5. Number of Words:            {len(words)}")
        print(f"6. Final Word Timestamp:       {final_word_ts:.3f} s ({words[-1]['word']})")
        print(f"   Speech Coverage:            {coverage:.1f}% (Tail silence: {silence_tail:.2f}s)")
        print("-" * 70)
        print("7. Complete Readable Transcript:")
        print("-" * 70)
        for idx, seg in enumerate(segments, 1):
            print(f"   [{seg['start']:05.2f} -> {seg['end']:05.2f}] {seg['text']}")
        print("-" * 70)
        print("8. First 30 Words with Timestamps:")
        print("-" * 70)
        for w in words[:30]:
            print(f"   {format_timestamp_ms(w['start'])} {w['word']}")
        print("=" * 70)
        print(f"Saved complete word-level transcript to: {parsed.out}")

        return 0
    except Exception as e:
        print(f"❌ Transcription error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
