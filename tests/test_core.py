import os
from pathlib import Path

import pytest

import speech_to_text_fixed as st


def test_iter_audio_files_in_dir_filters_supported_exts(tmp_path: Path):
    (tmp_path / "a.wav").write_bytes(b"RIFF")
    (tmp_path / "b.mp3").write_bytes(b"ID3")
    (tmp_path / "c.txt").write_text("nope")

    files = st._iter_audio_files_in_dir(tmp_path)
    assert (tmp_path / "a.wav") in files
    assert (tmp_path / "b.mp3") in files
    assert (tmp_path / "c.txt") not in files


def test_transcribe_file_missing_raises(tmp_path: Path):
    cfg = st.EngineConfig(engine="google", language="en-US")
    missing = tmp_path / "missing.wav"
    with pytest.raises(st.AudioReadError):
        st.transcribe_file(missing, cfg=cfg)


def test_validate_language_rejects_empty():
    with pytest.raises(ValueError):
        st._validate_language("")

