"""Engine selection, faster-whisper result conversion and the --engine/--language options."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from opentranscriber import engines
from opentranscriber.cli import transcribe_media
from opentranscriber.vad import SAMPLE_RATE, AudioChunk


def _fake_faster_model():
    seg = SimpleNamespace(
        seek=0,
        start=0.0,
        end=2.5,
        text=" Olá mundo",
        tokens=(1, 2, 3),
        temperature=0.0,
        avg_logprob=-0.2,
        compression_ratio=1.1,
        no_speech_prob=0.01,
    )
    model = MagicMock()
    model.transcribe.return_value = (iter([seg]), SimpleNamespace(language="pt"))
    return model


class TestFasterEngine:
    def test_result_matches_whisper_shape(self):
        eng = engines.FasterEngine()
        eng._model = _fake_faster_model()
        out = eng.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), "pt")
        assert out["language"] == "pt"
        assert out["text"] == " Olá mundo"
        seg = out["segments"][0]
        assert (seg["id"], seg["start"], seg["end"]) == (0, 0.0, 2.5)
        assert seg["tokens"] == [1, 2, 3]  # JSON-serializable list, not a tuple
        eng._model.transcribe.assert_called_once()
        assert eng._model.transcribe.call_args.kwargs == {"beam_size": 1, "language": "pt"}

    def test_result_works_with_chunk_merge_and_writers(self, tmp_path):
        from whisper.utils import get_writer

        from opentranscriber.vad import merge_chunk_results

        eng = engines.FasterEngine()
        eng._model = _fake_faster_model()
        r = eng.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))
        merged = merge_chunk_results([(r, 10.0)])
        assert merged["segments"][0]["start"] == pytest.approx(10.0)
        get_writer("srt", str(tmp_path))(merged, str(tmp_path / "a.base.mp3"))
        assert "Olá mundo" in (tmp_path / "a.base.srt").read_text(encoding="utf-8")

    def test_missing_library_gives_install_hint(self):
        with patch.dict(sys.modules, {"faster_whisper": None}):
            with pytest.raises(RuntimeError, match="uv sync --extra faster"):
                engines.FasterEngine().load("base")

    def test_loads_int8_on_cpu(self):
        fake_mod = MagicMock()
        with patch.dict(sys.modules, {"faster_whisper": fake_mod}):
            engines.FasterEngine().load("turbo")
        fake_mod.WhisperModel.assert_called_once_with("turbo", device="cpu", compute_type="int8")


def test_unknown_engine_rejected():
    with pytest.raises(RuntimeError, match="Unknown engine"):
        engines.get_engine("nope")


def test_openai_engine_passes_language_and_fp16_off():
    eng = engines.OpenAIEngine()
    eng._model = MagicMock()
    audio = np.zeros(SAMPLE_RATE, dtype=np.float32)
    eng.transcribe(audio, "pt")
    eng._model.transcribe.assert_called_once_with(audio, fp16=False, language="pt")


class TestPipeline:
    def test_chunks_use_selected_engine_and_language(self, tmp_path):
        f = tmp_path / "a.mp3"
        f.write_bytes(b"x")
        stt = MagicMock()
        stt.transcribe.return_value = {"text": "x", "language": "pt", "segments": [{"start": 0, "end": 1, "text": "x"}]}
        chunk = AudioChunk(np.zeros(10 * SAMPLE_RATE, dtype=np.float32), 0.0, 10.0)
        with (
            patch("opentranscriber.cli.engines.get_engine", return_value=stt) as get,
            patch("opentranscriber.vad.resume_or_detect_and_chunk", return_value=(None, [chunk], [])),
        ):
            transcribe_media(str(f), "base", "srt", use_vad=True, engine="faster", language="pt")
        get.assert_called_once_with("faster")
        stt.load.assert_called_once_with("base")
        assert stt.transcribe.call_args.args[1] == "pt"
        assert (tmp_path / "a.base.faster.srt").exists()

    def test_load_failure_becomes_runtime_error(self, tmp_path):
        f = tmp_path / "a.mp3"
        f.write_bytes(b"x")
        with patch("opentranscriber.cli.engines.get_engine", side_effect=RuntimeError("needs faster-whisper")):
            with pytest.raises(RuntimeError, match="Failed to load model"):
                transcribe_media(str(f), "base", "srt", use_vad=False, engine="faster")


class TestCliOptions:
    def test_defaults_forward_nothing_extra(self, runner, cli_app, tmp_path):
        f = tmp_path / "a.mp3"
        f.touch()
        with patch("opentranscriber.cli.transcribe_media") as t:
            runner.invoke(cli_app, [str(f)])
        t.assert_called_once_with(str(f), "base", "srt", use_vad=True)

    def test_engine_language_and_turbo_are_forwarded(self, runner, cli_app, tmp_path):
        f = tmp_path / "a.mp3"
        f.touch()
        with patch("opentranscriber.cli.transcribe_media") as t:
            result = runner.invoke(cli_app, [str(f), "-e", "faster", "-l", "pt", "--model", "turbo"])
        assert result.exit_code == 0
        t.assert_called_once_with(str(f), "turbo", "srt", use_vad=True, engine="faster", language="pt")

    def test_unknown_engine_rejected(self, runner, cli_app, tmp_path):
        f = tmp_path / "a.mp3"
        f.touch()
        assert runner.invoke(cli_app, [str(f), "--engine", "nope"]).exit_code == 2

    def test_recordings_transcribe_accepts_engine(self, runner, cli_app, tmp_path):
        (tmp_path / "call-1.mp3").write_bytes(b"x")
        with patch("opentranscriber.cli.transcribe_media") as t:
            result = runner.invoke(
                cli_app, ["recordings", "transcribe", "1", "--dir", str(tmp_path), "--engine", "faster", "-l", "pt"]
            )
        assert result.exit_code == 0
        assert t.call_args.kwargs == {"use_vad": True, "engine": "faster", "language": "pt"}
