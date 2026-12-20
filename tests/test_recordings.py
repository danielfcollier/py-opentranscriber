"""Recordings listing, reference resolution and the `recordings` CLI commands."""

from __future__ import annotations

import os
from unittest.mock import patch

import numpy as np
import pytest

from opentranscriber import recordings
from opentranscriber.checkpoints import checkpoint_path


@pytest.fixture
def folder(tmp_path):
    """Three recordings with increasing mtimes: old.mp3 < call-b.mp3 < call-a.mp3 (newest)."""
    for i, name in enumerate(["old.mp3", "call-b.mp3", "call-a.mp3"]):
        f = tmp_path / name
        f.write_bytes(b"x" * 100)
        os.utime(f, (1_700_000_000 + i * 100, 1_700_000_000 + i * 100))
    (tmp_path / "notes.txt").write_text("not audio")
    return tmp_path


class TestList:
    def test_newest_first_and_audio_only(self, folder):
        names = [r.path.name for r in recordings.list_recordings(folder, with_duration=False)]
        assert names == ["call-a.mp3", "call-b.mp3", "old.mp3"]

    def test_missing_folder_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            recordings.list_recordings(tmp_path / "nope")

    def test_status_new_transcribed_and_in_progress(self, folder):
        (folder / "old.srt").write_text("1")
        (folder / "old.txt").write_text("t")
        ckpt = checkpoint_path(str(folder / "call-b.mp3"))
        ckpt.write_text('{"total_chunks": 4, "completed": [{}, {}]}', encoding="utf-8")
        status = {r.path.name: r.status for r in recordings.list_recordings(folder, with_duration=False)}
        assert status["call-a.mp3"] == "new"
        assert status["old.mp3"] == "transcribed (srt,txt)"
        assert status["call-b.mp3"] == "in progress (2/4 chunks)"


class TestResolve:
    def test_by_number(self, folder):
        assert recordings.resolve("1", folder).name == "call-a.mp3"
        assert recordings.resolve("3", folder).name == "old.mp3"

    def test_number_out_of_range(self, folder):
        with pytest.raises(FileNotFoundError, match="No recording #9"):
            recordings.resolve("9", folder)

    def test_by_unique_prefix_and_stem(self, folder):
        assert recordings.resolve("old", folder).name == "old.mp3"
        assert recordings.resolve("call-a", folder).name == "call-a.mp3"

    def test_ambiguous_prefix(self, folder):
        with pytest.raises(FileNotFoundError, match="ambiguous"):
            recordings.resolve("call", folder)

    def test_existing_path_wins(self, folder):
        assert recordings.resolve(str(folder / "old.mp3")) == folder / "old.mp3"


class TestFormatting:
    @pytest.mark.parametrize("secs,expected", [(None, "?"), (59, "0:59"), (75, "1:15"), (3725, "1:02:05")])
    def test_duration(self, secs, expected):
        assert recordings.format_duration(secs) == expected

    @pytest.mark.parametrize("n,expected", [(500, "500 B"), (2048, "2.0 KB"), (5 * 1024**2, "5.0 MB")])
    def test_size(self, n, expected):
        assert recordings.format_size(n) == expected


class TestCli:
    def test_list_command(self, runner, cli_app, folder):
        result = runner.invoke(cli_app, ["recordings", "list", "--dir", str(folder), "--no-duration"])
        assert result.exit_code == 0
        assert "call-a.mp3" in result.output and "old.mp3" in result.output

    def test_bare_recordings_lists(self, runner, cli_app, folder, monkeypatch):
        monkeypatch.setenv(recordings.ENV_DIR, str(folder))
        result = runner.invoke(cli_app, ["recordings"])
        assert result.exit_code == 0
        assert "call-a.mp3" in result.output

    def test_empty_folder(self, runner, cli_app, tmp_path):
        result = runner.invoke(cli_app, ["recordings", "list", "--dir", str(tmp_path), "--no-duration"])
        assert result.exit_code == 0
        assert "No recordings" in result.output

    def test_transcribe_by_number(self, runner, cli_app, folder):
        with patch("opentranscriber.cli.transcribe_media") as mock_t:
            result = runner.invoke(cli_app, ["recordings", "transcribe", "1", "--dir", str(folder), "--model", "small"])
        assert result.exit_code == 0
        mock_t.assert_called_once_with(str(folder / "call-a.mp3"), "small", "srt", use_vad=True)

    def test_transcribe_unknown_reference_exits_1(self, runner, cli_app, folder):
        result = runner.invoke(cli_app, ["recordings", "transcribe", "42", "--dir", str(folder)])
        assert result.exit_code == 1

    def test_old_invocation_still_works(self, runner, cli_app, tmp_path):
        f = tmp_path / "a.mp3"
        f.touch()
        with patch("opentranscriber.cli.transcribe_media") as mock_t:
            result = runner.invoke(cli_app, [str(f), "--model", "tiny"])
        assert result.exit_code == 0
        mock_t.assert_called_once_with(str(f), "tiny", "srt", use_vad=True)


class TestHelpCommand:
    def test_help_word_prints_guide(self, runner, cli_app):
        result = runner.invoke(cli_app, ["help"])
        assert result.exit_code == 0
        assert "LONG AUDIO" in result.output and "recordings transcribe" in result.output

    def test_help_shows_configured_folder(self, runner, cli_app, tmp_path, monkeypatch):
        monkeypatch.setenv(recordings.ENV_DIR, str(tmp_path))
        result = runner.invoke(cli_app, ["help"])
        assert str(tmp_path) in result.output


class TestModelInOutputName:
    def test_writer_audio_path_embeds_model_and_engine_before_extension(self):
        assert recordings.writer_audio_path("/r/call-1.mp3", "base", "faster").endswith("call-1.base.faster.mp3")
        assert recordings.writer_audio_path("/r/call-1.mp3", "base").endswith("call-1.base.openai.mp3")

    def test_status_lists_model_tagged_outputs(self, folder):
        (folder / "old.base.faster.srt").write_text("1")
        (folder / "old.small.openai.txt").write_text("t")
        (folder / "old.srt").write_text("legacy")
        status = {r.path.name: r.status for r in recordings.list_recordings(folder, with_duration=False)}
        assert status["old.mp3"] == "transcribed (base.faster.srt,small.openai.txt,srt)"

    def test_other_recording_with_similar_name_is_not_confused(self, folder):
        (folder / "call-a.v2.mp3").write_bytes(b"x")  # a different recording, not an output
        (folder / "call-a.base.openai.srt").write_text("1")
        status = {r.path.name: r.status for r in recordings.list_recordings(folder, with_duration=False)}
        assert status["call-a.mp3"] == "transcribed (base.openai.srt)"

    def test_transcribe_media_writes_model_and_engine_in_file_name(self, folder):
        from unittest.mock import MagicMock

        from opentranscriber.cli import transcribe_media

        fake = MagicMock()
        fake.transcribe.return_value = {
            "text": "hi",
            "language": "en",
            "segments": [{"start": 0.0, "end": 1.0, "text": "hi"}],
        }
        with (
            patch("opentranscriber.cli.engines.get_engine", return_value=fake),
            patch("whisper.load_audio", return_value=np.zeros(16000, dtype=np.float32)),
        ):
            transcribe_media(str(folder / "old.mp3"), "small", "srt", use_vad=False)
        assert (folder / "old.small.openai.srt").exists()
        assert not (folder / "old.srt").exists()
