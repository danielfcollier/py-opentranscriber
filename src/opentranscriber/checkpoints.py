"""Checkpoint file helpers.

Kept free of heavy imports (torch, whisper) so that listing recordings and
reading progress stay instant.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path


def checkpoint_path(file_path: str) -> Path:
    """Return the checkpoint file path for a given input file.

    Falls back to a location under the system temp dir when the input's
    directory isn't writable (e.g. Program Files, a locked network share).
    """
    p = Path(file_path).resolve()
    if os.access(p.parent, os.W_OK):
        return p.with_name(p.name + ".checkpoint.json")

    digest = hashlib.sha256(str(p).encode("utf-8")).hexdigest()[:16]
    fallback_dir = Path(tempfile.gettempdir()) / "opentranscriber_checkpoints"
    fallback_dir.mkdir(parents=True, exist_ok=True)
    return fallback_dir / f"{p.name}.{digest}.checkpoint.json"


def file_fingerprint(file_path: str) -> dict[str, int]:
    """Cheap identity of the input file (size + mtime), stored in checkpoints.

    Lets a resume detect that the file was replaced or re-recorded under the
    same name, instead of silently stitching old results onto new audio.
    """
    st = os.stat(file_path)
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}


def read_progress(file_path: str) -> tuple[int, int] | None:
    """Return (completed_chunks, total_chunks) from an existing checkpoint, or None."""
    ckpt = checkpoint_path(file_path)
    if not ckpt.exists():
        return None
    try:
        data = json.loads(ckpt.read_text(encoding="utf-8"))
        return len(data["completed"]), int(data["total_chunks"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
