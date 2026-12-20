import logging
import os
import time
from enum import Enum
from importlib.metadata import PackageNotFoundError, version as pkg_version
from pathlib import Path
from typing import Annotated

import typer
from typer.core import TyperGroup
from whisper.utils import get_writer

from opentranscriber import engines, recordings, setup_logging

logger = logging.getLogger(__name__)

try:
    __version__ = pkg_version("opentranscriber")
except PackageNotFoundError:
    __version__ = "unknown"

_CONTEXT_SETTINGS = {"help_option_names": ["--help", "-h"]}


class ModelSize(str, Enum):
    tiny = "tiny"
    base = "base"
    small = "small"
    medium = "medium"
    large = "large"
    turbo = "turbo"


class Engine(str, Enum):
    openai = "openai"
    faster = "faster"


class OutputFormat(str, Enum):
    txt = "txt"
    srt = "srt"
    vtt = "vtt"
    tsv = "tsv"
    json = "json"


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"opentranscriber {__version__}")
        raise typer.Exit()


# Annotated type aliases (gear pattern)
InputFileArg = Annotated[Path, typer.Argument(help="Path to the audio/video file")]
ModelOption = Annotated[
    ModelSize,
    typer.Option("--model", "-m", help="Whisper model size (default: base; turbo = large-v3-turbo, fast and accurate)"),
]
EngineOption = Annotated[
    Engine,
    typer.Option(
        "--engine",
        "-e",
        help="openai (default, PyTorch) or faster (faster-whisper int8, ~2x faster on CPU; uv sync --extra faster)",
    ),
]
LanguageOption = Annotated[
    str | None,
    typer.Option("--language", "-l", help="Spoken language code, e.g. pt or en (default: auto-detect per chunk)"),
]
FormatOption = Annotated[OutputFormat, typer.Option("--format", "-f", help="Output format (default: srt)")]
VadOption = Annotated[
    bool, typer.Option("--vad/--no-vad", help="Voice Activity Detection (filters silence before transcription)")
]
VersionOption = Annotated[
    bool | None,
    typer.Option("--version", "-v", callback=_version_callback, is_eager=True, help="Show version and exit."),
]
DirOption = Annotated[
    Path | None,
    typer.Option("--dir", "-d", help=f"Recordings folder (default: ${recordings.ENV_DIR} or ~/Recordings)"),
]

_GROUP_FLAGS = {"--help", "-h", "--version", "-v"}


class _DefaultToTranscribe(TyperGroup):
    """Keep `opentranscriber-cli FILE [options]` working now that there are subcommands."""

    def parse_args(self, ctx, args):
        if args and args[0] not in self.commands and args[0] not in _GROUP_FLAGS:
            args = ["transcribe", *args]
        return super().parse_args(ctx, args)


main = typer.Typer(
    cls=_DefaultToTranscribe,
    help="Local, privacy-focused audio/video transcription powered by Whisper.",
    context_settings=_CONTEXT_SETTINGS,
    no_args_is_help=True,
)
recordings_app = typer.Typer(
    help="List and transcribe recordings (e.g. the output of `record call`).",
    context_settings=_CONTEXT_SETTINGS,
)
main.add_typer(recordings_app, name="recordings")


@main.callback()
def _root(version: VersionOption = None) -> None:
    """Local, privacy-focused audio/video transcription powered by Whisper."""


def _run(path: str, model: ModelSize, format: OutputFormat, vad: bool, engine: Engine, language: str | None) -> None:
    """Run a transcription and translate failures into clean CLI exits."""
    setup_logging()
    # engine/language are only forwarded when they differ from the defaults
    extra: dict = {}
    if engine != Engine.openai:
        extra["engine"] = engine.value
    if language:
        extra["language"] = language
    try:
        transcribe_media(path, model.value, format.value, use_vad=vad, **extra)
    except KeyboardInterrupt:
        typer.echo("")  # newline after the ^C on the terminal
        if vad:
            typer.secho(
                "Interrupted. Run the same command again to resume from where you left off.",
                fg=typer.colors.YELLOW,
            )
        else:
            typer.secho("Interrupted.", fg=typer.colors.YELLOW)
        raise typer.Exit(0)
    except (FileNotFoundError, RuntimeError) as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(1)


@main.command()
def transcribe(
    input_file: InputFileArg,
    model: ModelOption = ModelSize.base,
    format: FormatOption = OutputFormat.srt,
    vad: VadOption = True,
    engine: EngineOption = Engine.openai,
    language: LanguageOption = None,
) -> None:
    """Transcribe an audio or video file."""
    _run(str(input_file), model, format, vad, engine, language)


_HELP_TEXT = """\
opentranscriber-cli - local, private audio/video transcription (Whisper)

USAGE
  opentranscriber-cli FILE [--model M] [--engine E] [--language L] [--format F] [--no-vad]
  opentranscriber-cli recordings [list] [--dir D]
  opentranscriber-cli recordings transcribe REF [--model M] [--engine E] [--language L] ...
  opentranscriber-cli help

COMMANDS
  transcribe FILE        transcribe one audio/video file (also the default: the word
                         "transcribe" can be omitted)
  recordings [list]      list recordings in the recordings folder, newest first, with
                         length, size and status
  recordings transcribe  transcribe one of them; REF is the list number (1 = newest),
                         a file name, or a unique name prefix
  help                   this text; `--help` on any command shows its options

OPTIONS
  --model, -m   {models}   (default: base; bigger = slower and more accurate)
  --engine, -e  {engines}   (default: openai; see ENGINES)
  --language, -l           spoken language code, e.g. pt or en (default: auto-detect per chunk)
  --format, -f  {formats}   (default: srt)
  --vad/--no-vad           split at silences first (default: on, see LONG AUDIO)
  --dir, -d     recordings folder
  --version, -v

RECORDINGS
  Folder: {folder}
          (change it with --dir or the {env} variable)
  Meant for the output of `record call`. Status column:
    new                          nothing done yet
    in progress (12/40 chunks)   an interrupted run, will resume
    transcribed (base.faster.srt)  transcripts found next to the audio (model.engine.format)
  The transcript is written next to the audio, named <audio>.<model>.<engine>.<format>
  (e.g. call-20261218-140131.base.faster.srt), so different models or engines never
  overwrite each other.

ENGINES AND MODELS
  openai   openai-whisper on PyTorch (fp32). The default.
  faster   faster-whisper (CTranslate2, int8). Same models and about the same text, around
           1.7x-2x faster on CPU in our tests. Optional install: uv sync --extra faster
  turbo    large-v3-turbo: close to `large` accuracy at a fraction of the cost; a good
           first choice for Portuguese or other languages where `base` makes mistakes.
  Tip: pass --language (e.g. -l pt). Without it each chunk detects the language by itself,
  which wastes time and can flip language on short or noisy chunks.
  Behind a corporate proxy the first model download of `faster` may need
  HF_HUB_DISABLE_XET=1 (this tool sets it for you unless you already did).

LONG AUDIO (how chunking works)
  With VAD on, a silence detector finds the speech and the audio is cut at natural
  pauses into chunks of about 45 s (60 s max). Each chunk is transcribed on its own, a
  progress/ETA line is logged after every chunk, and progress is saved to
  FILE.checkpoint.json after each one.
    - Ctrl+C, then run the same command again: it resumes where it stopped.
    - If the audio file is replaced under the same name, the old checkpoint is
      ignored, so old and new audio are never mixed.
    - Speech shorter than 1 s is treated as noise; anything longer is kept.
    - The checkpoint is deleted when the transcription finishes.
  --no-vad sends the whole file to Whisper at once: no chunks, no resume.

NOTES
  - Everything runs locally; nothing is sent to the internet. The first use of a model
    downloads it once.
  - Needs ffmpeg (and ffprobe, for the recordings lengths).
  - Transcribing is CPU-heavy: a long recording keeps the CPU busy for a long time.
    Use a smaller --model if the machine gets hot.
"""


@main.command("help")
def help_cmd() -> None:
    """Show the full guide: commands, recordings, chunking and notes."""
    typer.echo(
        _HELP_TEXT.format(
            models=" | ".join(m.value for m in ModelSize),
            engines=" | ".join(e.value for e in Engine),
            formats=" | ".join(f.value for f in OutputFormat),
            folder=recordings.default_dir(),
            env=recordings.ENV_DIR,
        )
    )


@recordings_app.callback(invoke_without_command=True)
def _recordings_default(ctx: typer.Context) -> None:
    """With no subcommand, list the recordings."""
    if ctx.invoked_subcommand is None:
        list_cmd()


@recordings_app.command("list")
def list_cmd(
    directory: DirOption = None,
    no_duration: Annotated[bool, typer.Option("--no-duration", help="Skip ffprobe (faster on huge folders)")] = False,
) -> None:
    """List recordings, newest first, with duration and transcription status."""
    try:
        recs = recordings.list_recordings(directory, with_duration=not no_duration)
    except FileNotFoundError as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    folder = directory or recordings.default_dir()
    if not recs:
        typer.echo(f"No recordings in {folder}")
        return
    typer.echo(f"{folder}\n")
    typer.echo(f"{'#':>3}  {'Name':<34} {'Date':<16} {'Length':>8} {'Size':>9}  Status")
    for i, r in enumerate(recs, 1):
        typer.echo(
            f"{i:>3}  {r.path.name[:34]:<34} {r.modified:%Y-%m-%d %H:%M} "
            f"{recordings.format_duration(r.duration):>8} {recordings.format_size(r.size):>9}  {r.status}"
        )
    typer.echo("\nTranscribe one with: opentranscriber-cli recordings transcribe <#|name>")


@recordings_app.command("transcribe")
def recordings_transcribe(
    ref: Annotated[str, typer.Argument(help="List number (1 = newest), file name or unique name prefix")],
    directory: DirOption = None,
    model: ModelOption = ModelSize.base,
    format: FormatOption = OutputFormat.srt,
    vad: VadOption = True,
    engine: EngineOption = Engine.openai,
    language: LanguageOption = None,
) -> None:
    """Transcribe a recording picked from the list. The transcript is saved next to it."""
    try:
        path = recordings.resolve(ref, directory)
    except FileNotFoundError as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    typer.echo(f"Recording: {path}")
    _run(str(path), model, format, vad, engine, language)


def transcribe_media(
    file_path: str,
    model_type: str,
    output_format: str,
    *,
    use_vad: bool = True,
    engine: str = "openai",
    language: str | None = None,
) -> None:
    """
    Core transcription logic with optional VAD pre-processing.
    Raises exceptions on failure instead of exiting directly.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    chunks = None
    chunk_results: list = []
    if use_vad:
        from opentranscriber.vad import checkpoint_path, resume_or_detect_and_chunk

        ckpt = checkpoint_path(file_path)
        _, chunks, chunk_results = resume_or_detect_and_chunk(file_path, ckpt)

    logger.info(f"Loading Whisper model: {model_type} (engine: {engine})...")
    try:
        stt = engines.get_engine(engine)
        stt.load(model_type)
    except Exception as e:
        raise RuntimeError(f"Failed to load model: {e}") from e

    logger.info(f"Transcribing '{file_path}'...")
    try:
        if use_vad and chunks:
            from opentranscriber.vad import merge_chunk_results, save_checkpoint

            start_idx = len(chunk_results)
            if start_idx > 0:
                logger.info(f"Resuming from chunk {start_idx + 1}/{len(chunks)}")

            todo_audio = sum(c.end - c.start for c in chunks[start_idx:])
            done_audio = 0.0
            t0 = time.monotonic()
            for i, chunk in enumerate(chunks[start_idx:], start_idx + 1):
                logger.info(f"Transcribing chunk {i}/{len(chunks)} [{chunk.start:.1f}s–{chunk.end:.1f}s]...")
                r = stt.transcribe(chunk.audio, language)
                chunk_results.append((r, chunk.start))
                save_checkpoint(ckpt, file_path, chunks, chunk_results)
                done_audio += chunk.end - chunk.start
                elapsed = time.monotonic() - t0
                if done_audio < todo_audio:
                    eta = elapsed / done_audio * (todo_audio - done_audio)
                    logger.info(f"Progress: {100 * done_audio / todo_audio:.0f}%, about {eta / 60:.1f} min left")

            result = merge_chunk_results(chunk_results)
            ckpt.unlink(missing_ok=True)
        else:
            import whisper

            result = stt.transcribe(whisper.load_audio(file_path), language)
    except Exception as e:
        raise RuntimeError(f"Transcription failed: {e}") from e

    output_directory = os.path.dirname(file_path) or "."
    logger.info(f"Saving output as {output_format.upper()}...")
    try:
        writer = get_writer(output_format, output_directory)
        writer(result, recordings.writer_audio_path(file_path, model_type, engine))
        out_name = f"{Path(file_path).stem}.{model_type}.{engine}.{output_format}"
        logger.info(f"Success! Saved {out_name} in: {os.path.abspath(output_directory)}")
    except Exception as e:
        raise RuntimeError(f"Failed to save file: {e}") from e
