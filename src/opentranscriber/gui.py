import logging
import os
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
import webbrowser
from tkinter import filedialog, messagebox, ttk

import pygame
import whisper
import whisper.transcribe
from whisper.utils import get_writer

from opentranscriber import engines, setup_ffmpeg_path, setup_logging, suppress_ffmpeg_console
from opentranscriber.recordings import writer_audio_path

logger = logging.getLogger(__name__)

# Formats pygame's SDL2_mixer backend can play natively; anything else needs
# transcoding before it can be used for editor playback/scrubbing.
PYGAME_NATIVE_AUDIO_EXTS = {".wav", ".ogg", ".mp3", ".flac"}


class TkinterTqdm:
    """
    A specific tqdm-like class that redirects progress to a Tkinter progress bar.
    """

    def __init__(self, *args, **kwargs):
        self.total = kwargs.get("total", 100)
        self.current = 0
        self.unit = kwargs.get("unit", "it")
        self.on_progress = getattr(TkinterTqdm, "on_progress_callback", None)

    def update(self, n=1):
        self.current += n
        if self.on_progress:
            self.on_progress(self.current, self.total)

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class TqdmShim:
    """Shim for whisper versions that import tqdm as a module."""

    tqdm = TkinterTqdm


class TranscriberApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Open Transcriber")
        self.root.geometry("800x800")

        # State Variables
        self.output_dir = None
        self.audio_path = None
        self.transcription_result = None
        self.segment_widgets = []
        self._playback_temp_path = None

        # Pagination & Audio State
        self.current_page = 0
        self.PAGE_SIZE = 50
        self.audio_total_duration = 0
        self.audio_start_offset = 0
        self.is_user_seeking = False

        # Threading
        self.cancel_event = threading.Event()
        self.worker_thread = None
        self._active_checkpoint = None
        self._result_model = None
        self._result_engine = "openai"
        self._language = None

        # Config
        self.model_var = tk.StringVar(value="base")
        self.format_var = tk.StringVar(value="srt")
        self.engine_var = tk.StringVar(value="openai")
        self.language_var = tk.StringVar(value="auto")
        self.use_vad = tk.BooleanVar(value=True)

        # Start with the Main Menu
        self.setup_main_menu()

    # =========================================================================
    # VIEW 1: Main Menu (Selection & Config)
    # =========================================================================
    def setup_main_menu(self):
        self._clear_window()

        # Header
        tk.Label(self.root, text="Audio and Video Transcription through AI", font=("Helvetica", 16, "bold")).pack(
            pady=10
        )

        # Options
        options_frame = tk.Frame(self.root)
        options_frame.pack(pady=5)

        tk.Label(options_frame, text="Model Size:").pack(side=tk.LEFT, padx=5)
        # English-only ".en" variants are excluded: they skip language detection
        # and only help for English audio, which isn't this app's use case.
        multilingual_models = [m for m in whisper.available_models() if not m.endswith(".en")]
        self.model_menu = ttk.Combobox(
            options_frame,
            textvariable=self.model_var,
            values=multilingual_models,
            state="readonly",
            width=14,
        )
        self.model_menu.pack(side=tk.LEFT, padx=5)

        tk.Label(options_frame, text="Format:").pack(side=tk.LEFT, padx=5)
        self.format_menu = ttk.Combobox(
            options_frame, textvariable=self.format_var, values=["srt", "txt"], state="readonly", width=6
        )
        self.format_menu.pack(side=tk.LEFT, padx=5)

        # Second row: engine and language
        engine_frame = tk.Frame(self.root)
        engine_frame.pack(pady=2)
        tk.Label(engine_frame, text="Engine:").pack(side=tk.LEFT, padx=5)
        self.engine_menu = ttk.Combobox(
            engine_frame, textvariable=self.engine_var, values=list(engines.ENGINE_NAMES), state="readonly", width=8
        )
        self.engine_menu.pack(side=tk.LEFT, padx=5)
        tk.Label(engine_frame, text="Language:").pack(side=tk.LEFT, padx=5)
        # editable: any Whisper language code works; "auto" detects it per chunk
        self.language_menu = ttk.Combobox(
            engine_frame, textvariable=self.language_var, values=["auto", "pt", "en", "es", "fr", "de", "it"], width=6
        )
        self.language_menu.pack(side=tk.LEFT, padx=5)

        # VAD Option
        vad_frame = tk.Frame(self.root)
        vad_frame.pack(pady=2)
        self.vad_check = ttk.Checkbutton(
            vad_frame,
            text="Enable Voice Activity Detection (recommended for long files)",
            variable=self.use_vad,
        )
        self.vad_check.pack()

        # File Selection
        self.label_file = tk.Label(self.root, text="No file selected", fg="gray", wraplength=400)
        self.label_file.pack(pady=5)

        # Buttons
        btn_frame = tk.Frame(self.root)
        btn_frame.pack(pady=5)

        self.btn_select = tk.Button(btn_frame, text="Select Media File", command=self.select_file, height=2, width=20)
        self.btn_select.pack(side=tk.LEFT, padx=5)

        self.btn_cancel = tk.Button(
            btn_frame, text="Cancel", command=self.cancel_transcription, state=tk.DISABLED, height=2, width=10, fg="red"
        )
        self.btn_cancel.pack(side=tk.LEFT, padx=5)

        # Progress Bar
        self.progress = ttk.Progressbar(self.root, orient="horizontal", length=400, mode="determinate")

        # Status
        self.status_label = tk.Label(self.root, text="Ready", fg="blue")
        self.status_label.pack(pady=10)

        self._setup_credits()

    def _setup_credits(self):
        credits_frame = tk.Frame(self.root)
        credits_frame.pack(side=tk.BOTTOM, pady=20)

        tk.Label(credits_frame, text="Created by Daniel Collier", font=("Arial", 9, "bold")).pack()

        link_linkedin = tk.Label(
            credits_frame,
            text="linkedin.com/in/danielfcollier",
            font=("Arial", 9, "underline"),
            fg="blue",
            cursor="hand2",
        )
        link_linkedin.pack(pady=(0, 15))
        link_linkedin.bind("<Button-1>", lambda e: webbrowser.open("https://www.linkedin.com/in/danielfcollier/"))

        # Support Section
        tk.Label(credits_frame, text="Para Brasileiros (Pix)", font=("Arial", 8, "bold")).pack()
        link_pix = tk.Label(
            credits_frame, text="☕ Me dê um café", font=("Arial", 9, "underline"), fg="blue", cursor="hand2"
        )
        link_pix.pack(pady=(0, 10))
        link_pix.bind("<Button-1>", lambda e: webbrowser.open("https://livepix.gg/danielcollier"))

        tk.Label(credits_frame, text="International Support", font=("Arial", 8, "bold")).pack()
        link_coffee = tk.Label(
            credits_frame, text="☕ Buy me a coffee", font=("Arial", 9, "underline"), fg="blue", cursor="hand2"
        )
        link_coffee.pack()
        link_coffee.bind("<Button-1>", lambda e: webbrowser.open("https://www.buymeacoffee.com/danielcollier"))

    # =========================================================================
    # VIEW 2: Editor (Paginated & Slider)
    # =========================================================================
    def setup_editor_ui(self):
        self._clear_window()
        self.root.title(f"Editor - {os.path.basename(self.audio_path)}")

        # Calculate Duration
        segments = self.transcription_result.get("segments", [])
        if segments:
            self.audio_total_duration = segments[-1]["end"]
        else:
            self.audio_total_duration = 100  # Fallback

        # 1. Header (Controls + Slider)
        header_frame = tk.Frame(self.root, bg="#f0f0f0", pady=10)
        header_frame.pack(fill="x")

        # Top Row: Buttons
        btn_row = tk.Frame(header_frame, bg="#f0f0f0")
        btn_row.pack(fill="x", padx=10, pady=5)

        tk.Button(btn_row, text="⏸ Pause/Play", command=self.pause_audio).pack(side=tk.LEFT)

        # Pagination Controls
        tk.Button(btn_row, text="< Prev Page", command=self.prev_page).pack(side=tk.LEFT, padx=20)
        self.lbl_page = tk.Label(btn_row, text="Page 1", bg="#f0f0f0")
        self.lbl_page.pack(side=tk.LEFT)
        tk.Button(btn_row, text="Next Page >", command=self.next_page).pack(side=tk.LEFT, padx=20)

        tk.Button(btn_row, text="💾 Save & Finish", command=self.save_edits, bg="#ddffdd").pack(side=tk.RIGHT)

        # Bottom Row: Slider
        slider_row = tk.Frame(header_frame, bg="#f0f0f0")
        slider_row.pack(fill="x", padx=10)

        tk.Label(slider_row, text="Timeline:", bg="#f0f0f0").pack(side=tk.LEFT)
        self.seek_var = tk.DoubleVar()
        self.slider = ttk.Scale(
            slider_row,
            from_=0,
            to=self.audio_total_duration,
            orient="horizontal",
            variable=self.seek_var,
            command=self.on_slider_drag,
        )
        self.slider.pack(side=tk.LEFT, fill="x", expand=True, padx=10)
        self.slider.bind("<ButtonRelease-1>", self.on_slider_release)

        self.lbl_time = tk.Label(slider_row, text="00:00", bg="#f0f0f0", width=6)
        self.lbl_time.pack(side=tk.LEFT)

        # 2. Editor Area (Scrollable)
        canvas = tk.Canvas(self.root)
        scrollbar = tk.Scrollbar(self.root, orient="vertical", command=canvas.yview)
        self.scrollable_frame = tk.Frame(canvas)

        self.scrollable_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))

        canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # 3. Initialize Audio
        try:
            pygame.mixer.init()
            playback_path = self._prepare_playback_audio(self.audio_path)
            pygame.mixer.music.load(playback_path)
            self.update_slider_loop()  # Start the UI updater
        except Exception as e:
            messagebox.showwarning("Audio Error", f"Could not load audio: {e}")

        # 4. Render First Page
        self.current_page = 0
        self.render_page()

    def render_page(self):
        """Renders only a slice of segments to prevent UI freezing."""
        # 1. Clear existing widgets in the scroll frame
        for widget in self.scrollable_frame.winfo_children():
            widget.destroy()

        self.segment_widgets = []  # Reset widget list for THIS page (We need a strategy for full save)

        # Note: We need to store edits globally, not just in widgets.
        # But for simplicity in this pagination fix, we will commit edits to memory
        # before changing pages. *Implemented in change_page logic*

        segments = self.transcription_result.get("segments", [])
        start_idx = self.current_page * self.PAGE_SIZE
        end_idx = start_idx + self.PAGE_SIZE
        page_segments = segments[start_idx:end_idx]

        self.lbl_page.config(text=f"Page {self.current_page + 1} / {len(segments) // self.PAGE_SIZE + 1}")

        for i, seg in enumerate(page_segments):
            # global_index is needed to map back to main list
            self._create_segment_row(start_idx + i, seg)

    def _create_segment_row(self, global_index, segment):
        row = tk.Frame(self.scrollable_frame, pady=5)
        row.pack(fill="x", padx=5)

        start_str = self._format_time(segment["start"])
        lbl_time = tk.Label(row, text=f"{start_str}", font=("Consolas", 8), width=6)
        lbl_time.pack(side=tk.LEFT)

        btn_play = tk.Button(row, text="▶", command=lambda s=segment["start"]: self.play_segment(s))
        btn_play.pack(side=tk.LEFT, padx=5)

        txt = tk.Text(row, height=3, width=50, wrap="word", font=("Arial", 10))
        txt.insert("1.0", segment["text"].strip())
        txt.pack(side=tk.LEFT, fill="x", expand=True, padx=5)

        # We assume segment_widgets corresponds to the CURRENT PAGE indices
        self.segment_widgets.append({"widget": txt, "global_index": global_index})

    def commit_page_edits(self):
        """Saves text from current page widgets back to the main memory structure."""
        segments = self.transcription_result["segments"]
        for item in self.segment_widgets:
            idx = item["global_index"]
            widget = item["widget"]
            # Save back to memory
            segments[idx]["text"] = widget.get("1.0", "end-1c")

    def next_page(self):
        self.commit_page_edits()
        total_pages = len(self.transcription_result["segments"]) // self.PAGE_SIZE
        if self.current_page < total_pages:
            self.current_page += 1
            self.render_page()

    def prev_page(self):
        self.commit_page_edits()
        if self.current_page > 0:
            self.current_page -= 1
            self.render_page()

    def _prepare_playback_audio(self, path):
        """Return a path pygame's mixer can load, transcoding via ffmpeg if needed.

        pygame's SDL2_mixer backend only plays wav/ogg/mp3/flac natively, so
        m4a/mp4/mkv sources are transcoded to a temp wav for editor playback.
        The original file is left untouched (used for saving results).
        """
        if os.path.splitext(path)[1].lower() in PYGAME_NATIVE_AUDIO_EXTS:
            return path

        fd, tmp_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        subprocess.run(
            ["ffmpeg", "-y", "-i", path, "-vn", tmp_path],
            check=True,
            capture_output=True,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
        self._playback_temp_path = tmp_path
        return tmp_path

    # =========================================================================
    # Audio Logic: Seeking & Updates
    # =========================================================================
    def update_slider_loop(self):
        """Updates the slider position based on audio playback."""
        if pygame.mixer.music.get_busy() and not self.is_user_seeking:
            # Pygame get_pos returns milliseconds played SINCE LAST PLAY command
            current_play_time = pygame.mixer.music.get_pos() / 1000.0
            total_time = self.audio_start_offset + current_play_time

            self.seek_var.set(total_time)
            self.lbl_time.config(text=self._format_time(total_time))

        # Schedule next check
        if hasattr(self, "slider"):  # Check if UI still exists
            self.root.after(500, self.update_slider_loop)

    def on_slider_drag(self, value):
        self.is_user_seeking = True

    def on_slider_release(self, event):
        """User finished dragging: Seek audio."""
        seek_time = self.seek_var.get()
        self.play_segment(seek_time)
        self.is_user_seeking = False

    def play_segment(self, start_time):
        try:
            self.audio_start_offset = float(start_time)
            pygame.mixer.music.play(start=self.audio_start_offset)
            self.seek_var.set(self.audio_start_offset)
        except Exception as e:
            logger.error(f"Audio error: {e}")

    def pause_audio(self):
        if pygame.mixer.music.get_busy():
            pygame.mixer.music.pause()
        else:
            pygame.mixer.music.unpause()

    # =========================================================================
    # Logic: Transcription
    # =========================================================================
    def select_file(self):
        path = filedialog.askopenfilename(filetypes=[("Media", "*.mp4 *.mp3 *.wav *.mkv *.m4a *.ogg")])
        if path:
            self.label_file.config(text=f"Selected: {os.path.basename(path)}")
            self.start_transcription(path)

    def start_transcription(self, file_path):
        self.btn_select.config(state=tk.DISABLED)
        self.btn_cancel.config(state=tk.NORMAL)
        self.model_menu.config(state="disabled")
        self.format_menu.config(state="disabled")
        self.vad_check.config(state="disabled")
        self.engine_menu.config(state="disabled")
        self.language_menu.config(state="disabled")

        # Setup Progress Bar
        self.progress.pack(pady=5, before=self.status_label)
        self.progress["value"] = 0
        self.progress["maximum"] = 100

        self.cancel_event.clear()
        self.update_status("Starting worker...", "orange")

        model_size = self.model_var.get()
        self._result_model = model_size
        self._result_engine = self.engine_var.get()
        lang = self.language_var.get().strip().lower()
        self._language = None if lang in ("", "auto") else lang
        self.worker_thread = threading.Thread(target=self.run_worker, args=(file_path, model_size))
        self.worker_thread.daemon = True
        self.worker_thread.start()

    def _update_progress_bar(self, current, total):
        def _update():
            if total:
                self.progress["maximum"] = total
                self.progress["value"] = current
                percent = int((current / total) * 100)
                self.status_label.config(text=f"Transcribing... {percent}%")

        self.root.after(0, _update)

    def run_worker(self, file_path, model_size):
        try:
            if self.cancel_event.is_set():
                raise InterruptedError()

            if self.use_vad.get():
                result = self._run_with_vad(file_path, model_size)
            else:
                result = self._run_full_file(file_path, model_size)

            if self.cancel_event.is_set():
                raise InterruptedError()

            self.transcription_result = result
            self.audio_path = file_path

            logger.info("Worker: Transcription complete. Opening editor.")
            self.root.after(0, self.setup_editor_ui)

        except InterruptedError:
            ckpt = self._active_checkpoint
            if ckpt is not None and ckpt.exists():
                self.update_status("Cancelled — re-open the file to resume.", "orange")
            else:
                self.update_status("Cancelled", "red")
            self._active_checkpoint = None
            self.root.after(0, self._reset_main_ui)
        except Exception as e:
            logger.error(f"Worker Error: {e}")
            self.update_status("Error", "red")
            self.root.after(0, lambda: messagebox.showerror("Error", str(e)))  # noqa
            self.root.after(0, self._reset_main_ui)

    def _announce_model_loading(self, model_size):
        """Warn the user when a model isn't cached yet: it can take a while to
        download (several GB for medium/large) and the UI would otherwise
        look frozen on "Loading Model..." with no explanation."""
        if self._result_engine != "openai":
            # faster-whisper keeps models in the Hugging Face cache, not whisper's
            self.update_status(f"Loading Model ({model_size}, {self._result_engine})... first use downloads it", "blue")
            return
        default_cache = os.path.join(os.path.expanduser("~"), ".cache")
        cache_dir = os.path.join(os.getenv("XDG_CACHE_HOME", default_cache), "whisper")
        url = whisper._MODELS.get(model_size)
        is_cached = url is not None and os.path.isfile(os.path.join(cache_dir, os.path.basename(url)))

        if is_cached:
            self.update_status(f"Loading Model ({model_size})...", "blue")
        else:
            self.update_status(f"Downloading Model ({model_size})... this may take a while", "orange")

    def _run_with_vad(self, file_path, model_size):
        """Transcribe using VAD-based chunking; supports checkpoint resume."""
        from opentranscriber.vad import (
            checkpoint_path,
            merge_chunk_results,
            resume_or_detect_and_chunk,
            save_checkpoint,
        )

        ckpt = checkpoint_path(file_path)
        self._active_checkpoint = ckpt
        self.update_status("Analyzing audio (VAD)...", "blue")
        logger.info("Worker: Running VAD / checkpoint check...")
        _, chunks, chunk_results = resume_or_detect_and_chunk(file_path, ckpt)

        if self.cancel_event.is_set():
            raise InterruptedError()

        start_idx = len(chunk_results)
        if start_idx > 0:
            self.update_status(f"Resuming from chunk {start_idx + 1}/{len(chunks)}...", "orange")

        self._announce_model_loading(model_size)
        logger.info("Worker: Loading model (%s)...", self._result_engine)
        stt = engines.get_engine(self._result_engine)
        stt.load(model_size)

        if self.cancel_event.is_set():
            raise InterruptedError()

        for i, chunk in enumerate(chunks[start_idx:], start_idx):
            if self.cancel_event.is_set():
                raise InterruptedError()

            status = f"Transcribing chunk {i + 1}/{len(chunks)}..."
            self.update_status(status, "purple")
            logger.info("Worker: %s [%.1f s–%.1f s]", status, chunk.start, chunk.end)

            r = stt.transcribe(chunk.audio, self._language)
            chunk_results.append((r, chunk.start))
            save_checkpoint(ckpt, file_path, chunks, chunk_results)

            pct = int((i + 1) / len(chunks) * 100)
            self.root.after(0, lambda p=pct: self.progress.config(value=p))

        ckpt.unlink(missing_ok=True)
        return merge_chunk_results(chunk_results)

    def _run_full_file(self, file_path, model_size):
        """Transcribe the entire file at once (original behaviour)."""
        self._announce_model_loading(model_size)
        logger.info("Worker: Loading model (%s)...", self._result_engine)
        stt = engines.get_engine(self._result_engine)
        stt.load(model_size)

        if self.cancel_event.is_set():
            raise InterruptedError()

        self.update_status("Transcribing...", "purple")
        logger.info("Worker: Transcribing...")

        # --- MONKEY PATCH START ---
        TkinterTqdm.on_progress_callback = self._update_progress_bar
        transcribe_module = sys.modules["whisper.transcribe"]
        original_tqdm = transcribe_module.tqdm

        if hasattr(original_tqdm, "tqdm"):
            transcribe_module.tqdm = TqdmShim
        else:
            transcribe_module.tqdm = TkinterTqdm

        try:
            # openai-whisper decodes the path itself (and reports progress through the tqdm
            # patch above); faster-whisper needs the decoded array (no progress callback).
            audio = file_path if self._result_engine == "openai" else whisper.load_audio(file_path)
            return stt.transcribe(audio, self._language)
        finally:
            transcribe_module.tqdm = original_tqdm
        # --- MONKEY PATCH END ---

    # =========================================================================
    # Helpers & Saving
    # =========================================================================
    def save_edits(self):
        try:
            # Important: Commit the edits from the CURRENT page before saving
            self.commit_page_edits()

            output_format = self.format_var.get()
            output_dir = os.path.dirname(self.audio_path)

            writer = get_writer(output_format, output_dir)
            model_name = self._result_model or self.model_var.get()
            writer(self.transcription_result, writer_audio_path(self.audio_path, model_name, self._result_engine))

            messagebox.showinfo("Success", f"Saved to:\n{output_dir}")

            pygame.mixer.music.stop()
            pygame.mixer.quit()
            self._cleanup_playback_audio()
            self.setup_main_menu()

        except Exception as e:
            messagebox.showerror("Save Error", str(e))

    def _cleanup_playback_audio(self):
        if self._playback_temp_path:
            try:
                os.remove(self._playback_temp_path)
            except OSError:
                pass
            self._playback_temp_path = None

    def _clear_window(self):
        for widget in self.root.winfo_children():
            widget.destroy()

    def _reset_main_ui(self):
        try:
            self.progress.pack_forget()
            self.btn_select.config(state=tk.NORMAL)
            self.btn_cancel.config(state=tk.DISABLED)
            self.model_menu.config(state="readonly")
            self.format_menu.config(state="readonly")
            self.engine_menu.config(state="readonly")
            self.language_menu.config(state="normal")
            self.vad_check.config(state="normal")
        except Exception:
            pass

    def update_status(self, text, color):
        if hasattr(self, "status_label"):
            self.root.after(0, lambda: self.status_label.config(text=text, fg=color))

    def _format_time(self, seconds):
        m, s = divmod(int(seconds), 60)
        return f"{m:02d}:{s:02d}"

    def cancel_transcription(self):
        if self.worker_thread and self.worker_thread.is_alive():
            self.cancel_event.set()
            self.update_status("Cancelling...", "red")
            self.btn_cancel.config(state=tk.DISABLED)


def main():
    setup_logging()
    setup_ffmpeg_path()
    suppress_ffmpeg_console()
    root = tk.Tk()
    TranscriberApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
