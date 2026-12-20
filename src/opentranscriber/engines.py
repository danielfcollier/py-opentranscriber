"""Speech-to-text engines behind one small interface.

Both engines take a mono 16 kHz float32 numpy array (what the VAD chunks are)
and return an openai-whisper style result dict, so chunk merging, checkpoints
and the SRT/TXT/VTT/JSON writers work the same whichever engine produced it.

Heavy libraries are imported lazily so that `--help` and `recordings` stay fast
and the optional `faster-whisper` is only needed when it is selected.
"""

from __future__ import annotations

import os
from typing import Protocol

import numpy as np

ENGINE_NAMES = ("openai", "faster")


class Engine(Protocol):
    name: str

    def load(self, model: str) -> None: ...

    def transcribe(self, audio: np.ndarray, language: str | None = None) -> dict: ...


class OpenAIEngine:
    """The reference implementation (openai-whisper, PyTorch, fp32 on CPU)."""

    name = "openai"

    def load(self, model: str) -> None:
        import whisper

        self._model = whisper.load_model(model)

    def transcribe(self, audio: np.ndarray, language: str | None = None) -> dict:
        # fp16=False is crucial for CPU execution
        return self._model.transcribe(audio, fp16=False, language=language)


class FasterEngine:
    """faster-whisper (CTranslate2, int8 on CPU): same models, no PyTorch needed."""

    name = "faster"

    def load(self, model: str) -> None:
        try:
            # Behind TLS-inspecting corporate proxies the new Hugging Face "xet" transfer
            # protocol can hang forever on model downloads; plain HTTPS works. Respect an
            # explicit user setting.
            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            from faster_whisper import WhisperModel
        except ImportError as e:
            raise RuntimeError(
                "The 'faster' engine needs faster-whisper. Install it with: uv sync --extra faster"
            ) from e
        self._model = WhisperModel(model, device="cpu", compute_type="int8")

    def transcribe(self, audio: np.ndarray, language: str | None = None) -> dict:
        # beam_size=1 (greedy) matches what openai-whisper's Python API does by default
        segments, info = self._model.transcribe(audio, beam_size=1, language=language)
        out = []
        for i, s in enumerate(segments):  # lazy generator: decoding happens here
            out.append(
                {
                    "id": i,
                    "seek": s.seek,
                    "start": s.start,
                    "end": s.end,
                    "text": s.text,
                    "tokens": list(s.tokens),
                    "temperature": s.temperature,
                    "avg_logprob": s.avg_logprob,
                    "compression_ratio": s.compression_ratio,
                    "no_speech_prob": s.no_speech_prob,
                }
            )
        return {"text": "".join(seg["text"] for seg in out), "segments": out, "language": info.language}


_ENGINES = {"openai": OpenAIEngine, "faster": FasterEngine}


def get_engine(name: str) -> Engine:
    try:
        return _ENGINES[name]()
    except KeyError:
        raise RuntimeError(f"Unknown engine '{name}' (use: {', '.join(ENGINE_NAMES)})") from None
