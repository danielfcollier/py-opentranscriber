"""List and resolve audio recordings (e.g. the output of `record call`).

Light on purpose: no torch/whisper imports, so `recordings list` is instant.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from opentranscriber.checkpoints import read_progress
from opentranscriber.engines import ENGINE_NAMES

AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".mp4", ".mkv", ".webm"}
OUTPUT_EXTENSIONS = (".srt", ".txt", ".vtt", ".tsv", ".json")
ENV_DIR = "OPENTRANSCRIBER_RECORDINGS_DIR"


def writer_audio_path(audio_path: str, model: str, engine: str = "openai") -> str:
    """Name to hand to whisper's writers so the transcript is `<name>.<model>.<engine>.<ext>`.

    Whisper builds the output name from the audio name minus its extension, so the
    model and engine are embedded before the original extension:
    `call.mp3` -> `call.base.faster.mp3` -> `call.base.faster.srt`. The file does not
    need to exist; only the name is used.
    """
    p = Path(audio_path)
    return str(p.with_name(f"{p.stem}.{model}.{engine}{p.suffix}"))


def find_outputs(audio_path: Path) -> list[str]:
    """Transcripts next to *audio_path*, as labels like `base.faster.srt` (or `srt` for older, unnamed ones)."""
    labels = []
    prefix = audio_path.stem + "."
    for f in sorted(audio_path.parent.iterdir()):
        if f == audio_path or not f.name.startswith(prefix):
            continue
        for ext in OUTPUT_EXTENSIONS:
            if f.name.endswith(ext):
                middle = f.name[len(prefix) : -len(ext)]
                parts = middle.split(".")
                # "" legacy, "base" model only, "base.faster" model + known engine. Anything
                # else (e.g. "mp3.checkpoint" from FILE.mp3.checkpoint.json) is not a transcript.
                if len(parts) == 1 or (len(parts) == 2 and parts[1] in ENGINE_NAMES):
                    labels.append(f"{middle}{ext}" if middle else ext.lstrip("."))
                break
    return labels


def default_dir() -> Path:
    """Recordings folder: $OPENTRANSCRIBER_RECORDINGS_DIR, else ~/Recordings."""
    return Path(os.environ.get(ENV_DIR) or Path.home() / "Recordings").expanduser()


@dataclass
class Recording:
    path: Path
    size: int
    modified: datetime
    duration: float | None  # seconds, None when ffprobe is unavailable
    outputs: list[str]  # transcripts already next to the file, e.g. ["base.srt"]
    progress: tuple[int, int] | None  # (done, total) chunks of an interrupted run

    @property
    def status(self) -> str:
        if self.outputs:
            return "transcribed (" + ",".join(self.outputs) + ")"
        if self.progress:
            return f"in progress ({self.progress[0]}/{self.progress[1]} chunks)"
        return "new"


def probe_duration(path: Path) -> float | None:
    """Duration in seconds via ffprobe, or None if it cannot be read."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
            capture_output=True,
            text=True,
            timeout=15,
            creationflags=flags,
        )
        return float(out.stdout.strip()) if out.returncode == 0 and out.stdout.strip() else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def list_recordings(directory: Path | None = None, *, with_duration: bool = True) -> list[Recording]:
    """Audio/video files in *directory* (non-recursive), newest first."""
    directory = directory or default_dir()
    if not directory.is_dir():
        raise FileNotFoundError(f"Recordings folder not found: {directory}")

    found: list[Recording] = []
    for p in directory.iterdir():
        if not p.is_file() or p.suffix.lower() not in AUDIO_EXTENSIONS:
            continue
        st = p.stat()
        found.append(
            Recording(
                path=p,
                size=st.st_size,
                modified=datetime.fromtimestamp(st.st_mtime),
                duration=probe_duration(p) if with_duration else None,
                outputs=find_outputs(p),
                progress=read_progress(str(p)),
            )
        )
    found.sort(key=lambda r: r.modified, reverse=True)
    return found


def resolve(ref: str, directory: Path | None = None) -> Path:
    """Turn a user reference into a file path.

    *ref* may be a list index (1 = newest), an existing path, or a file name /
    unique name prefix inside the recordings folder.
    """
    if Path(ref).is_file():
        return Path(ref)

    recs = list_recordings(directory, with_duration=False)
    if ref.isdigit():
        i = int(ref)
        if not 1 <= i <= len(recs):
            raise FileNotFoundError(f"No recording #{i} (there are {len(recs)}). Run: recordings list")
        return recs[i - 1].path

    matches = [r.path for r in recs if r.path.name == ref or r.path.name.startswith(ref) or r.path.stem == ref]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise FileNotFoundError(f"No recording matches '{ref}'. Run: recordings list")
    names = ", ".join(m.name for m in matches[:5])
    raise FileNotFoundError(f"'{ref}' is ambiguous ({len(matches)} matches: {names}). Use the list number.")


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "?"
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def format_size(n: int) -> str:
    value = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{n} B"
