#!/usr/bin/env python3
"""speech_to_text.py

CLI Speech-to-Text transcription tool.

Features:
- Transcribe audio files (WAV/AIFF/FLAC via SpeechRecognition)
- Auto-convert common formats (MP3/M4A/OGG/etc.) to WAV via pydub + ffmpeg
- Live microphone recording
- Two engines: online Google Web Speech (default) and offline CMU Sphinx
- Progress indicator for longer audio files
- Batch transcription for multiple files in a folder

Notes:
- For MP3/M4A conversion you must have ffmpeg installed and accessible on PATH.
- For --engine sphinx you must have pocketsphinx installed.
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

# Suppress SpeechRecognition deprecation warnings caused by upstream.
warnings.filterwarnings(
    "ignore", category=DeprecationWarning, module="speech_recognition"
)

try:
    import speech_recognition as sr
except ImportError:
    print("Missing dependency. Install with: pip install SpeechRecognition")
    raise


SUPPORTED_NATIVE_EXTS = {".wav", ".aiff", ".aif", ".flac"}


class AudioTranscriptionError(RuntimeError):
    """Base error for transcription failures."""


class AudioConversionError(AudioTranscriptionError):
    """Raised when audio conversion to WAV fails."""


class AudioReadError(AudioTranscriptionError):
    """Raised when SpeechRecognition cannot read the audio."""


@dataclass(frozen=True)
class EngineConfig:
    engine: str
    language: str


def _is_ffmpeg_available() -> bool:
    # pydub uses ffmpeg from PATH
    return shutil.which("ffmpeg") is not None


def _normalized_path(p: str | os.PathLike[str]) -> Path:
    return Path(p).expanduser().resolve()


def _validate_language(language: str) -> None:
    if not language or not isinstance(language, str):
        raise ValueError("--language must be a non-empty string")


def convert_to_wav(
    input_path: str | os.PathLike[str], *, ffmpeg_required: bool = True
) -> str:
    """Convert non-native audio to a temporary WAV file.

    Requires:
      - pydub
      - ffmpeg on PATH

    Returns:
      path to converted WAV file (caller should delete when done).
    """

    input_path = str(input_path)

    if ffmpeg_required and not _is_ffmpeg_available():
        raise AudioConversionError(
            "ffmpeg not found on PATH. Install ffmpeg and ensure it's available in your PATH."
        )

    try:
        from pydub import AudioSegment
    except ImportError:
        raise AudioConversionError(
            "To transcribe non-WAV files, install pydub: pip install pydub"
        )

    in_path = Path(input_path)
    if not in_path.exists():
        raise AudioConversionError(f"Input file not found: {input_path}")

    fd, wav_path = tempfile.mkstemp(prefix=in_path.stem + "_", suffix=".wav")
    os.close(fd)

    try:
        audio = AudioSegment.from_file(input_path)
        audio.export(wav_path, format="wav")
    except Exception as e:
        # Cleanup temp
        if os.path.exists(wav_path):
            os.remove(wav_path)
        raise AudioConversionError(f"Failed converting '{input_path}' to WAV: {e}") from e

    return wav_path


def _run_recognition(
    recognizer: sr.Recognizer, audio_data: sr.AudioData, *, cfg: EngineConfig
) -> str:
    try:
        if cfg.engine == "sphinx":
            return recognizer.recognize_sphinx(audio_data)
        return recognizer.recognize_google(audio_data, language=cfg.language)
    except sr.UnknownValueError:
        return "[Could not understand audio]"
    except sr.RequestError as e:
        return f"[Recognition service error: {e}]"


def _get_audio_duration_seconds(audio_source_path: str) -> float:
    try:
        with sr.AudioFile(audio_source_path) as source:
            dur = getattr(source, "duration", 0.0) or 0.0
            return float(dur)
    except Exception:
        return 0.0


def transcribe_file(
    file_path: str | os.PathLike[str],
    *,
    cfg: EngineConfig,
    show_progress: bool = True,
    progress_chunk_seconds: float = 10.0,
) -> str:
    """Transcribe an audio file.

    For long audio, shows a progress indicator by splitting into fixed chunks
    (approximate progress based on duration).
    """

    p = _normalized_path(file_path)
    if not p.exists():
        raise AudioReadError(f"File not found: {p}")
    if not p.is_file():
        raise AudioReadError(f"Not a file: {p}")

    ext = p.suffix.lower()
    temp_wav: Optional[str] = None
    audio_source_path = str(p)

    if ext not in SUPPORTED_NATIVE_EXTS:
        temp_wav = convert_to_wav(p)
        audio_source_path = temp_wav

    recognizer = sr.Recognizer()

    try:
        duration_seconds = _get_audio_duration_seconds(audio_source_path)

        # If duration unknown/short, transcribe in one pass
        if (not show_progress) or duration_seconds <= progress_chunk_seconds:
            with sr.AudioFile(audio_source_path) as source:
                audio_data = recognizer.record(source)
            return _run_recognition(recognizer, audio_data, cfg=cfg)

        # Otherwise, chunked transcription for a progress indicator
        from tqdm import tqdm

        chunk_ms = int(progress_chunk_seconds * 1000)
        num_chunks = int(duration_seconds // progress_chunk_seconds) + 1
        out_parts: list[str] = []

        for idx in tqdm(range(num_chunks), desc="Transcribing", unit="chunk"):
            start_ms = int(idx * chunk_ms)
            end_ms = int(min((idx + 1) * chunk_ms, duration_seconds * 1000))

            if end_ms <= start_ms:
                continue

            offset_seconds = start_ms / 1000.0
            duration_for_chunk = max(0.0, (end_ms - start_ms) / 1000.0)

            with sr.AudioFile(audio_source_path) as chunk_source:
                audio_data = recognizer.record(
                    chunk_source,
                    offset=offset_seconds,
                    duration=duration_for_chunk,
                )

            part = _run_recognition(recognizer, audio_data, cfg=cfg)
            out_parts.append(part)

            # Small delay helps avoid overwhelming services in quick succession (google)
            if cfg.engine == "google":
                time.sleep(0.05)

        return "\n".join([part for part in out_parts if part])

    except sr.AudioFileError as e:
        raise AudioReadError(f"Could not read audio file '{p}': {e}") from e
    except AudioConversionError:
        raise
    except Exception as e:
        raise AudioReadError(f"Failed to transcribe '{p}': {e}") from e
    finally:
        if temp_wav and os.path.exists(temp_wav):
            os.remove(temp_wav)


def transcribe_microphone(
    *,
    cfg: EngineConfig,
    duration: Optional[int] = None,
    adjust_seconds: float = 1.0,
) -> str:
    recognizer = sr.Recognizer()

    with sr.Microphone() as source:
        print("Adjusting for ambient noise... please wait.")
        recognizer.adjust_for_ambient_noise(source, duration=adjust_seconds)
        print("Listening... speak now." + (f" (up to {duration}s)" if duration else ""))
        audio_data = recognizer.listen(source, phrase_time_limit=duration)

    print("Transcribing...")
    return _run_recognition(recognizer, audio_data, cfg=cfg)


def _iter_audio_files_in_dir(
    folder: str | os.PathLike[str], *, recursive: bool = False
) -> list[Path]:
    folder_path = _normalized_path(folder)
    if not folder_path.exists() or not folder_path.is_dir():
        raise ValueError(f"Folder not found or not a directory: {folder}")

    exts = SUPPORTED_NATIVE_EXTS | {
        ".mp3",
        ".m4a",
        ".aac",
        ".ogg",
        ".wma",
        ".mp4",
        ".webm",
    }

    if recursive:
        files = [
            p
            for p in folder_path.rglob("*")
            if p.is_file() and p.suffix.lower() in exts
        ]
    else:
        files = [
            p
            for p in folder_path.iterdir()
            if p.is_file() and p.suffix.lower() in exts
        ]

    return sorted(files)


def batch_transcribe(
    folder: str | os.PathLike[str],
    *,
    cfg: EngineConfig,
    output_dir: Optional[str | os.PathLike[str]] = None,
    overwrite: bool = False,
    recursive: bool = False,
) -> list[tuple[Path, Optional[Path], str]]:
    """Transcribe all supported audio files in a folder."""

    files = _iter_audio_files_in_dir(folder, recursive=recursive)
    if not files:
        raise AudioTranscriptionError("No audio files found in the specified folder.")

    out: list[tuple[Path, Optional[Path], str]] = []

    if output_dir is not None:
        output_dir_path = _normalized_path(output_dir)
        output_dir_path.mkdir(parents=True, exist_ok=True)
    else:
        output_dir_path = None

    for f in files:
        transcript_path: Optional[Path] = None

        if output_dir_path is not None:
            transcript_path = output_dir_path / (f.stem + ".txt")
            if transcript_path.exists() and not overwrite:
                out.append(
                    (f, transcript_path, f"[Skipped existing output: {transcript_path}]")
                )
                continue

        print(f"\n=== Processing: {f.name} ===")
        text = transcribe_file(f, cfg=cfg, show_progress=True)

        if transcript_path is not None:
            transcript_path.write_text(text, encoding="utf-8")
            print(f"Saved: {transcript_path}")

        out.append((f, transcript_path, text))

    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Speech-to-Text transcription tool")

    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--file", "-f", help="Path to an audio file to transcribe")
    source_group.add_argument("--mic", "-m", action="store_true", help="Record from microphone")
    source_group.add_argument("--folder", "-d", help="Path to a folder of audio files to transcribe (batch mode)")

    parser.add_argument(
        "--engine",
        choices=["google", "sphinx"],
        default="google",
        help="Recognition engine (default: google, needs internet). Use 'sphinx' for offline.",
    )
    parser.add_argument("--language", default="en-US", help="Language code (default: en-US)")
    parser.add_argument(
        "--duration",
        type=int,
        default=None,
        help="Max seconds to record from mic (default: until phrase ends/silence)",
    )

    parser.add_argument(
        "--output",
        "-o",
        help="Output .txt path (for --file) OR output directory (for --folder)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing transcript files in batch mode",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively scan for audio files in batch mode",
    )

    args = parser.parse_args(argv)
    _validate_language(args.language)

    cfg = EngineConfig(engine=args.engine, language=args.language)

    if args.engine == "sphinx":
        try:
            import pocketsphinx  # noqa: F401
        except ImportError:
            print("Missing dependency for --engine sphinx. Install with: pip install pocketsphinx")
            return 2

    if args.file:
        transcript = transcribe_file(args.file, cfg=cfg, show_progress=True)
        print("\n--- Transcript ---\n")
        print(transcript)
        if args.output:
            out_path = _normalized_path(args.output)
            out_path.write_text(transcript, encoding="utf-8")
            print(f"\nSaved transcript to: {out_path}")
        return 0

    if args.folder:
        if not args.output:
            print("Batch mode requires --output to specify the transcript output directory.")
            return 2
        batch_transcribe(
            args.folder,
            cfg=cfg,
            output_dir=args.output,
            overwrite=bool(args.overwrite),
            recursive=bool(args.recursive),
        )
        return 0

    transcript = transcribe_microphone(cfg=cfg, duration=args.duration)
    print("\n--- Transcript ---\n")
    print(transcript)
    if args.output:
        out_path = _normalized_path(args.output)
        out_path.write_text(transcript, encoding="utf-8")
        print(f"\nSaved transcript to: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

