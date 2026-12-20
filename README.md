# 🎙️ OpenTranscriber

> **A private, offline, and open-source audio/video transcription tool.**

OpenTranscriber is a powerful desktop application built with Python and OpenAI's **Whisper** technology. It allows you to transcribe video and audio files locally on your machine—ensuring your data never leaves your computer.

![License](https://img.shields.io/github/license/danielfcollier/py-transcriber)
![Python](https://img.shields.io/badge/python-3.12+-blue.svg)
![Status](https://img.shields.io/badge/status-active-success.svg)

## ✨ Features

* **🔒 100% Privacy:** Runs entirely offline. No data is sent to the cloud.
* **🧠 AI-Powered:** Uses OpenAI's state-of-the-art **Whisper** models (Tiny, Base, Small, Medium, Large).
* **🎞️ Media Support:** Works with MP4, MP3, WAV, MKV, FLAC, OGG, and M4A.
* **📝 Built-in Editor:**
    * **Live Preview:** Listen to the audio while editing segments.
    * **Pagination:** Handle large files smoothly without freezing.
    * **Timeline Seeking:** Click and drag to jump to specific parts of the audio.
* **⚙️ Formats:** Export to **SRT** (Subtitles) or **TXT** (Plain Text).
* **💻 Cross-Platform:** Designed for Windows, Linux, and macOS.

## 🚀 Installation

### Prerequisites
* **Python 3.12+**
* **FFmpeg** (Required for audio processing)
    * *Linux:* `sudo apt install ffmpeg`
    * *Mac:* `brew install ffmpeg`
    * *Windows:* Download from [ffmpeg.org](https://ffmpeg.org/download.html) (or use `choco install ffmpeg`).

### 1. Clone the Repository
```bash
git clone https://github.com/danielfcollier/py-opentranscriber.git
cd py-opentranscriber
```

### 2. Install Dependencies (using `uv`)

We use [uv](https://github.com/astral-sh/uv) for fast package management.

```bash
# Install uv if you don't have it
curl -LsSf https://astral.sh/uv/install.sh | sh

# Sync dependencies
uv sync
```

## 🖥️ Usage

You can run the application in two modes: **GUI (Graphic Interface)** or **CLI (Command Line)**.

### 🎨 Graphical Interface (Recommended)

Launch the visual tool to select files, choose models, and edit transcripts.

```bash
make run-gui
# OR
uv run opentranscriber-gui
```

**How to use:**

1. Click **Select Media File**.
2. Choose the **Model Size** (Base is fast, Large is accurate).
3. Click **Start Transcription**.
4. Once finished, the **Editor** will open.
5. Play the audio, correct the text, and click **Save & Finish**.

### ⌨️ Command Line Interface

For automation or headless servers.

```bash
make run-cli input_file="video.mp4"
# OR
uv run opentranscriber-cli "video.mp4" --model small --format srt
```

**Arguments:**

* `input_file`: Path to the file.
* `--model`: `tiny`, `base`, `small`, `medium`, `large` (default: base).
* `--format`: `srt` or `txt` (default: srt).

### 🎧 Recordings (list & transcribe)

Point OpenTranscriber at the folder where your recordings live (default `~/Recordings`,
or set `OPENTRANSCRIBER_RECORDINGS_DIR`) to list them and transcribe one by number or name.

```bash
uv run opentranscriber-cli recordings                 # list, newest first
uv run opentranscriber-cli recordings transcribe 1    # newest recording
uv run opentranscriber-cli recordings transcribe call-20261218-140131 --model small --format txt
```

The list shows each file's length and status: `new`, `in progress (12/40 chunks)` or
`transcribed (base.faster.srt)`. The transcript is saved next to the audio and named
`<audio>.<model>.<engine>.<format>` (e.g. `call-20261218-140131.base.faster.srt`), so running a
different model or engine never overwrites an earlier transcript.

**Engines, models and language.** Two engines share the same models and options:

```bash
uv run opentranscriber-cli recordings transcribe 1 --model turbo --language pt            # default engine
uv sync --extra faster                                                                    # one-time, optional
uv run opentranscriber-cli recordings transcribe 1 --model turbo --language pt --engine faster
```

* `--engine openai` (default): openai-whisper on PyTorch.
* `--engine faster`: faster-whisper (CTranslate2, int8). In our CPU tests it was about 1.7x-2x faster with
  the same output quality (97% word agreement on the `medium` model).
* `--model turbo`: large-v3-turbo, near-`large` accuracy at a fraction of the cost.
* `--language pt`: skips per-chunk language detection (faster and more stable on short chunks).

**Long recordings.** With VAD on (the default), the audio is split at natural silences into
chunks of about 45 s (60 s max), transcribed one at a time, with a progress/ETA line after each
chunk. Progress is checkpointed after every chunk: press `Ctrl+C` and run the same command again
to resume. If the audio file is replaced under the same name, the old checkpoint is discarded
instead of being mixed with the new audio.

## 🛠️ Development

### Project Structure

```text
src/opentranscriber/
├── gui.py          # Main GUI application (Tkinter)
├── cli.py          # Command Line Interface (transcribe, recordings)
├── vad.py          # VAD chunking, merge and checkpoint resume
├── checkpoints.py  # Checkpoint paths/progress (no heavy imports)
├── recordings.py   # Listing and resolving recordings
├── __main__.py     # Entry point
└── ...
```

### Running Tests and Linters

```bash
# Run Linting (Ruff)
make lint

# Run Security Scan (Trivy)
trivy fs .
```

## ☕ Support

If this tool saved you time, consider buying me a coffee!

* **🇧🇷 Brazilians (Pix):** [LivePix](https://livepix.gg/danielcollier)
* **🌍 International:** [BuyMeACoffee](https://www.buymeacoffee.com/danielcollier)


## 📄 License

This project is licensed under the **MIT License**. See the `LICENSE` file for details.
