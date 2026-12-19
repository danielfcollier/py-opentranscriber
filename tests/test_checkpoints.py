"""Checkpoint save/resume, including protection against a replaced input file."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from opentranscriber.checkpoints import checkpoint_path, file_fingerprint, read_progress
from opentranscriber.vad import SAMPLE_RATE, AudioChunk, resume_or_detect_and_chunk, save_checkpoint


@pytest.fixture
def media(tmp_path):
    f = tmp_path / "call.mp3"
    f.write_bytes(b"audio-v1")
    return f


def _chunks():
    return [
        AudioChunk(np.zeros(10 * SAMPLE_RATE, dtype=np.float32), 0.0, 10.0),
        AudioChunk(np.zeros(10 * SAMPLE_RATE, dtype=np.float32), 20.0, 30.0),
    ]


def _resume(media, ckpt):
    audio = np.zeros(40 * SAMPLE_RATE, dtype=np.float32)
    with (
        patch("whisper.load_audio", return_value=audio),
        patch("opentranscriber.vad.get_vad_model", return_value=MagicMock()),
    ):
        return resume_or_detect_and_chunk(str(media), ckpt)


class TestCheckpointPath:
    def test_next_to_input_when_writable(self, media):
        assert checkpoint_path(str(media)).name == "call.mp3.checkpoint.json"


class TestResume:
    def test_roundtrip_resumes_completed_chunks(self, media):
        ckpt = checkpoint_path(str(media))
        save_checkpoint(ckpt, str(media), _chunks(), [({"text": "a", "segments": []}, 0.0)])
        _, chunks, completed = _resume(media, ckpt)
        assert len(chunks) == 2
        assert len(completed) == 1

    def test_replaced_file_discards_checkpoint(self, media):
        ckpt = checkpoint_path(str(media))
        save_checkpoint(ckpt, str(media), _chunks(), [({"text": "a", "segments": []}, 0.0)])
        media.write_bytes(b"a completely different recording")  # same name, new content
        with patch("opentranscriber.vad.detect_speech_segments", return_value=[]):
            _, chunks, completed = _resume(media, ckpt)
        assert completed == []  # old results must not be stitched onto new audio
        assert len(chunks) == 1  # fell back to a fresh (no-speech) analysis

    def test_legacy_checkpoint_without_fingerprint_still_resumes(self, media):
        ckpt = checkpoint_path(str(media))
        save_checkpoint(ckpt, str(media), _chunks(), [({"text": "a", "segments": []}, 0.0)])
        data = json.loads(ckpt.read_text(encoding="utf-8"))
        data.pop("fingerprint")
        ckpt.write_text(json.dumps(data), encoding="utf-8")
        _, _, completed = _resume(media, ckpt)
        assert len(completed) == 1


class TestReadProgress:
    def test_none_without_checkpoint(self, media):
        assert read_progress(str(media)) is None

    def test_reports_done_and_total(self, media):
        save_checkpoint(checkpoint_path(str(media)), str(media), _chunks(), [({"text": "a", "segments": []}, 0.0)])
        assert read_progress(str(media)) == (1, 2)

    def test_corrupt_checkpoint_is_ignored(self, media):
        checkpoint_path(str(media)).write_text("{not json", encoding="utf-8")
        assert read_progress(str(media)) is None


def test_fingerprint_changes_with_content(media):
    before = file_fingerprint(str(media))
    media.write_bytes(b"longer different content")
    assert file_fingerprint(str(media)) != before
