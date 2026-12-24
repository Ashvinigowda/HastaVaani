import customtkinter as ctk
import cv2
import threading
import subprocess
import queue
import sys
import time

from pathlib import Path
from PIL import Image, ImageTk
import tkinter as tk
from sign_player import SignPlayer

from recognition_engine import RecognitionEngine


# ================= CONFIGURATION =================

BASE = Path(__file__).resolve().parent

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

BG = "#0B1120"
PANEL = "#151E2E"
ACCENT = "#0284C7"
GREEN = "#2DD4BF"
MUTED = "#94A3B8"
RED = "#991B1B"
WHITE = "#F1F5F9"


# ================= APPLICATION =================

class HastaVaani(ctk.CTk):

    def __init__(self):

        super().__init__()

        self.title("HastaVaani - ISL Translator")
        self.geometry("1100x650")
        self.minsize(800, 500)
        self.configure(fg_color=BG)

        self.after(
            100, lambda: self.state("zoomed")
        )

        self.running = False
        self.closing = False
        self.engine = None
        self.process = None
        self.player = None

        self.stop_event = threading.Event()

        self.commands = queue.Queue()
        self.messages = queue.Queue()
        self.frames = queue.Queue(maxsize=1)

        self.mode = ctk.StringVar(
            value="Sign to Speech"
        )

        self.model_mode = ctk.StringVar(
            value="Words"
        )

        self.auto_speak = ctk.BooleanVar(
            value=True
        )

        self.output_language = ctk.StringVar(value="English")
        self.camera_image = None
        self.last_prediction_display = None
        self.last_translation = ""
        self.playback_ready = False

        self.create_ui()
        self.update_mode()

        self.after(40, self.update_ui)

        self.protocol(
            "WM_DELETE_WINDOW",
            self.close_app
        )

    # ================= CREATE UI =================

    def create_ui(self):

        self.grid_columnconfigure(0, weight=1)

        # Only the camera area expands

        self.grid_rowconfigure(0, weight=0)
        self.grid_rowconfigure(1, weight=0)
        self.grid_rowconfigure(2, weight=0)
        self.grid_rowconfigure(3, weight=1)
        self.grid_rowconfigure(4, weight=0)
        self.grid_rowconfigure(5, weight=0)

        # ================= HEADER =================

        header = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )

        header.grid(
            row=0, column=0,
            sticky="ew",
            padx=20,
            pady=(8, 3)
        )

        ctk.CTkLabel(
            header,
            text="HastaVaani",
            font=("Segoe UI", 28, "bold"),
            text_color=WHITE
        ).pack()

        ctk.CTkLabel(
            header,
            text="AI-Powered Indian Sign Language Translator",
            font=("Segoe UI", 12),
            text_color=MUTED
        ).pack()

        # ================= MODE SELECTOR =================

        self.mode_selector = ctk.CTkSegmentedButton(
            self,
            values=[
                "Sign to Speech",
                "Speech to Sign",
                "Text to Sign"
            ],
            variable=self.mode,
            command=self.update_mode,
            height=35,
            font=("Segoe UI", 13, "bold"),
            selected_color=ACCENT
        )

        self.mode_selector.grid(
            row=1, column=0,
            sticky="ew",
            padx=20,
            pady=5
        )

        # ================= FIXED MAIN BUTTONS =================

        controls = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )

        controls.grid(
            row=2, column=0,
            sticky="ew",
            padx=20,
            pady=5
        )

        controls.grid_columnconfigure(0, weight=1)
        controls.grid_columnconfigure(1, weight=1)

        self.start_button = ctk.CTkButton(
            controls,
            text="Start Camera",
            command=self.start,
            height=38,
            font=("Segoe UI", 14, "bold"),
            fg_color=ACCENT,
            hover_color="#0369A1"
        )

        self.start_button.grid(
            row=0, column=0,
            sticky="ew",
            padx=(0, 5)
        )

        self.stop_button = ctk.CTkButton(
            controls,
            text="Stop",
            command=self.stop,
            height=38,
            font=("Segoe UI", 14, "bold"),
            fg_color=RED,
            hover_color="#7F1D1D",
            state="disabled"
        )

        self.stop_button.grid(
            row=0, column=1,
            sticky="ew",
            padx=(5, 0)
        )

        # ================= MAIN AREA =================

        self.main = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )

        self.main.grid(
            row=3, column=0,
            sticky="nsew",
            padx=20,
            pady=5
        )

        self.main.grid_columnconfigure(
            0, weight=3, minsize=300
        )

        self.main.grid_columnconfigure(
            1, weight=2, minsize=280
        )

        self.main.grid_rowconfigure(
            0, weight=1
        )

        # ================= CAMERA PANEL =================

        self.camera_panel = ctk.CTkFrame(
            self.main,
            fg_color=PANEL,
            corner_radius=12
        )

        self.camera_panel.grid(
            row=0, column=0,
            sticky="nsew",
            padx=(0, 5)
        )

        self.camera_panel.grid_columnconfigure(
            0, weight=1
        )

        self.camera_panel.grid_rowconfigure(
            1, weight=1
        )

        self.preview_title = ctk.CTkLabel(
            self.camera_panel,
            text="Live Camera Preview",
            font=("Segoe UI", 16, "bold")
        )

        self.preview_title.grid(
            row=0, column=0,
            pady=5
        )

        # Prevent the image from expanding the window

        self.preview_container = ctk.CTkFrame(
            self.camera_panel,
            fg_color="#050914",
            corner_radius=10,
            width=300,
            height=150
        )

        self.preview_container.grid(
            row=1, column=0,
            sticky="nsew",
            padx=8,
            pady=(0, 8)
        )

        self.preview_container.grid_propagate(False)

        self.preview_container.grid_columnconfigure(
            0, weight=1
        )

        self.preview_container.grid_rowconfigure(
            0, weight=1
        )

        self.preview = tk.Label(
            self.preview_container, text="Camera is off",
            bg="#050914", fg=MUTED, font=("Segoe UI", 15)
        )

        self.preview.grid(
            row=0, column=0,
            sticky="nsew"
        )

        self.playback_controls = ctk.CTkFrame(self.camera_panel, fg_color=PANEL)
        self.playback_controls.grid(row=2, column=0, sticky="ew", padx=8, pady=6)
        self.playback_controls.grid_columnconfigure(0, weight=1)
        self.progress = ctk.CTkProgressBar(self.playback_controls)
        self.progress.grid(row=0, column=0, sticky="ew", padx=8, pady=5)
        self.progress.set(0)
        bar = ctk.CTkFrame(self.playback_controls, fg_color="transparent")
        bar.grid(row=1, column=0, pady=5)
        self.play_buttons = []
        for title, action in [("Previous", "previous"), ("Pause", "pause"),
                              ("Next", "next"), ("Replay", "replay")]:
            b = ctk.CTkButton(bar, text=title, width=75,
                              command=lambda a=action: self.playback_action(a), state="disabled")
            b.pack(side="left", padx=3)
            self.play_buttons.append(b)
        self.speed = ctk.CTkOptionMenu(bar, values=["0.5x", "0.75x", "1x", "1.5x", "2x"],
                                       width=75, command=self.change_speed)
        self.speed.set("1x")
        self.speed.pack(side="left", padx=3)

        # ================= RIGHT PANEL =================

        self.right = ctk.CTkScrollableFrame(
            self.main,
            fg_color=PANEL,
            corner_radius=12,
            scrollbar_button_color="#334155"
        )

        self.right.grid(
            row=0, column=1,
            sticky="nsew",
            padx=(5, 0)
        )

        self.right.grid_columnconfigure(
            0, weight=1
        )

        self.options = ctk.CTkFrame(
            self.right,
            fg_color="transparent"
        )

        self.options.grid(
            row=0, column=0,
            sticky="ew",
            padx=8,
            pady=5
        )

        self.model_selector = ctk.CTkSegmentedButton(
            self.options,
            values=["Alphabets", "Words"],
            variable=self.model_mode,
            command=self.update_vocabulary,
            height=32
        )

        self.vocabulary = ctk.CTkLabel(
            self.options,
            text="141 trained word signs",
            text_color=GREEN,
            font=("Segoe UI", 12)
        )

        self.threshold_label = ctk.CTkLabel(
            self.options,
            text="Confidence threshold: 80%"
        )

        self.threshold = ctk.CTkSlider(
            self.options,
            from_=0.50,
            to=0.95,
            number_of_steps=45,
            command=self.change_threshold
        )

        self.threshold.set(0.80)

        self.auto_switch = ctk.CTkSwitch(
            self.options,
            text="Automatic speech",
            variable=self.auto_speak,
            command=self.change_auto_speak
        )

        self.language_label = ctk.CTkLabel(self.options, text="Output language")
        self.language_selector = ctk.CTkOptionMenu(
            self.options, values=["English", "Hindi", "Kannada"],
            variable=self.output_language, command=self.change_language
        )
        self.duration_label = ctk.CTkLabel(
            self.options,
            text="Recording duration (seconds)"
        )

        self.duration = ctk.CTkOptionMenu(
            self.options,
            values=["5", "8", "10", "15"]
        )

        self.duration.set("8")

        self.text_input = ctk.CTkTextbox(
            self.options,
            height=85,
            font=("Segoe UI", 15),
            fg_color=BG,
            border_width=1,
            border_color="#334155"
        )

        # ================= PREDICTION =================

        self.prediction_panel = ctk.CTkFrame(
            self.right,
            fg_color=BG,
            corner_radius=10
        )

        self.prediction_panel.grid(
            row=1, column=0,
            sticky="ew",
            padx=8,
            pady=5
        )

        ctk.CTkLabel(
            self.prediction_panel,
            text="Recognized Sign",
            text_color=MUTED
        ).pack(pady=(6, 0))

        self.prediction = ctk.CTkLabel(
            self.prediction_panel,
            text="Waiting...",
            font=("Segoe UI", 25, "bold"),
            text_color=GREEN,
            wraplength=280
        )

        self.prediction.pack(pady=4)

        self.confidence = ctk.CTkLabel(
            self.prediction_panel,
            text="Confidence: 0%"
        )

        self.confidence.pack()

        self.confidence_bar = ctk.CTkProgressBar(
            self.prediction_panel,
            progress_color=GREEN,
            height=8
        )

        self.confidence_bar.pack(
            fill="x",
            padx=15,
            pady=8
        )

        self.confidence_bar.set(0)

        # ================= OUTPUT LOG =================

        ctk.CTkLabel(
            self.right,
            text="Activity Log",
            text_color=MUTED,
            font=("Segoe UI", 12)
        ).grid(
            row=2, column=0,
            sticky="w",
            padx=10
        )

        self.output = ctk.CTkTextbox(
            self.right,
            fg_color=BG,
            font=("Consolas", 11),
            height=90,
            wrap="word"
        )

        self.output.grid(
            row=3, column=0,
            sticky="ew",
            padx=8,
            pady=(3, 8)
        )

        self.output.configure(state="disabled")

        # ================= SENTENCE PANEL =================

        self.sentence_panel = ctk.CTkFrame(
            self,
            fg_color=PANEL,
            corner_radius=12
        )

        self.sentence_panel.grid(
            row=4, column=0,
            sticky="ew",
            padx=20,
            pady=5
        )

        self.sentence_panel.grid_columnconfigure(
            0, weight=1
        )

        ctk.CTkLabel(
            self.sentence_panel,
            text="Recognized Sentence",
            text_color=MUTED,
            font=("Segoe UI", 12)
        ).grid(
            row=0, column=0,
            sticky="w",
            padx=10,
            pady=(4, 0)
        )

        self.sentence = ctk.CTkTextbox(
            self.sentence_panel,
            height=45,
            font=("Segoe UI", 17),
            fg_color=BG,
            wrap="word"
        )

        self.sentence.grid(
            row=1, column=0,
            sticky="ew",
            padx=10,
            pady=4
        )

        self.sentence.configure(state="disabled")

        sentence_controls = ctk.CTkFrame(
            self.sentence_panel,
            fg_color="transparent"
        )

        sentence_controls.grid(
            row=2, column=0,
            sticky="ew",
            padx=10,
            pady=(0, 5)
        )

        self.sentence_buttons = []

        for i, (title, command) in enumerate([
            ("Speak", "speak"),
            ("Delete Last", "delete"),
            ("Clear", "clear")
        ]):

            sentence_controls.grid_columnconfigure(
                i, weight=1
            )

            button = ctk.CTkButton(
                sentence_controls,
                text=title,
                command=lambda c=command:
                    self.send_command(c),
                fg_color="#334155",
                height=30,
                state="disabled"
            )

            button.grid(
                row=0, column=i,
                sticky="ew",
                padx=3
            )

            self.sentence_buttons.append(button)

        # ================= FOOTER =================

        footer = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )

        footer.grid(
            row=5, column=0,
            sticky="ew",
            padx=20,
            pady=(0, 5)
        )

        self.status = ctk.CTkLabel(
            footer,
            text="Ready",
            text_color=GREEN,
            font=("Segoe UI", 12)
        )

        self.status.pack(side="left")

        ctk.CTkLabel(
            footer,
            text="ISL Translator | Multilingual Speech",
            text_color=MUTED,
            font=("Segoe UI", 11)
        ).pack(side="right")

    # ================= MODE SWITCHING =================

    def update_mode(self, value=None):

        for widget in self.options.winfo_children():
            widget.pack_forget()

        mode = self.mode.get()
        self.playback_ready = False
        self.last_translation = ""
        self.progress.set(0)
        self.refresh_playback_controls()
        if mode == "Sign to Speech":
            self.playback_controls.grid_remove()
        else:
            self.playback_controls.grid()

        self.preview.configure(image="")
        self.camera_image = None

        if mode == "Sign to Speech":

            self.preview_title.configure(
                text="Live Camera Preview"
            )

            self.model_selector.pack(
                fill="x", pady=3
            )

            self.vocabulary.pack(pady=2)

            self.threshold_label.pack(pady=2)

            self.threshold.pack(
                fill="x", pady=4
            )

            self.auto_switch.pack(pady=5)
            self.language_label.pack(pady=(4, 0))
            self.language_selector.pack(fill="x", pady=3)

            self.start_button.configure(
                text="Start Camera"
            )

            self.preview.configure(
                text="Camera is off"
            )

            self.prediction_panel.grid()
            self.sentence_panel.grid()

            self.update_vocabulary()

        elif mode == "Speech to Sign":

            self.preview_title.configure(
                text="Speech to Sign"
            )

            self.duration_label.pack(pady=5)
            self.duration.pack(pady=5)

            self.start_button.configure(
                text="Record & Translate"
            )

            self.preview.configure(
                text="Microphone Mode\n\n"
                     "Click Record & Translate\n\n"
                     "Sign videos will play here"
            )

            self.prediction_panel.grid_remove()
            self.sentence_panel.grid_remove()

        else:

            self.preview_title.configure(
                text="Text to Sign"
            )

            self.text_input.pack(
                fill="x", pady=5
            )

            self.start_button.configure(
                text="Translate Text"
            )

            self.preview.configure(
                text="Text to Sign\n\n"
                     "Enter a sentence and translate"
            )

            self.prediction_panel.grid_remove()
            self.sentence_panel.grid_remove()

        self.prediction.configure(
            text="Waiting..."
        )

        self.confidence.configure(
            text="Confidence: 0%"
        )

        self.confidence_bar.set(0)

    # ================= SETTINGS =================

    def sync_threshold(self):

        if self.model_mode.get() == "Words":
            value = 0.80
        else:
            value = 0.95

        self.threshold.set(value)

        self.threshold_label.configure(
            text=f"Confidence threshold: {value:.0%}"
        )

    def update_vocabulary(self, value=None):

        if self.model_mode.get() == "Words":
            text = "141 trained word signs"
        else:
            text = "35 alphabet and number signs"

        self.vocabulary.configure(text=text)
        self.sync_threshold()

    def change_threshold(self, value):

        self.threshold_label.configure(
            text=f"Confidence threshold: {value:.0%}"
        )

        if self.running:
            self.commands.put(
                ("threshold", value)
            )

    def change_auto_speak(self):

        if self.running:
            self.commands.put(
                ("auto_speak", self.auto_speak.get())
            )

    def change_language(self, value):
        if self.running:
            self.commands.put(("language", value))

    def send_command(self, command):

        if (
            self.running
            and self.mode.get() == "Sign to Speech"
        ):
            self.commands.put((command, None))

    # ================= START =================

    def refresh_playback_controls(self):
        active = self.running and self.playback_ready and not self.stop_event.is_set()
        for b in self.play_buttons[:3]:
            b.configure(state="normal" if active else "disabled")
        self.play_buttons[3].configure(state="normal" if active or (not self.running and self.last_translation) else "disabled")
        if not active:
            self.play_buttons[1].configure(text="Pause")

    def change_speed(self, value):
        if self.player is not None:
            self.player.set_speed(float(value.rstrip("x")))

    def playback_action(self, action):
        if self.running and self.playback_ready and self.player is not None and not self.stop_event.is_set():
            if action == "pause":
                paused = self.player.toggle_pause()
                self.play_buttons[1].configure(text="Resume" if paused else "Pause")
                self.status.configure(text="Paused" if paused else "Playing")
                return
            {"previous": self.player.previous_sign, "next": self.player.next_sign,
             "replay": self.player.replay}[action]()
            self.play_buttons[1].configure(text="Pause")
            self.status.configure(text="Playing")
        elif action == "replay" and not self.running and self.last_translation:
            self.start(replay_text=self.last_translation)

    def start(self, replay_text=None):

        if self.running or self.closing:
            return

        mode = self.mode.get()

        if replay_text is not None:
            text = replay_text
        elif mode == "Text to Sign":

            text = self.text_input.get(
                "1.0", "end"
            ).strip()

            if not text:
                self.log("Please enter some text.")
                return

        self.running = True

        self.stop_event.clear()
        self.playback_ready = False
        self.progress.set(0)
        self.refresh_playback_controls()

        self.commands = queue.Queue()
        self.frames = queue.Queue(maxsize=1)
        self.last_prediction_display = None

        self.start_button.configure(
            state="disabled"
        )

        self.stop_button.configure(
            state="normal"
        )

        self.mode_selector.configure(
            state="disabled"
        )

        self.model_selector.configure(
            state="disabled"
        )

        self.status.configure(
            text="Loading...",
            text_color=GREEN
        )

        if mode == "Sign to Speech":

            self.set_sentence("")

            self.preview.configure(
                text="Loading AI model...",
                image=""
            )

            checkpoint = (
                "camera_words_v3.pt"
                if self.model_mode.get() == "Words"
                else "camera.pt"
            )

            self.sync_threshold()

            threading.Thread(
                target=self.camera_worker,
                args=(
                    BASE / "models" / checkpoint,
                    self.threshold.get(),
                    self.auto_speak.get(),
                    self.output_language.get()
                ),
                daemon=True
            ).start()

        elif mode == "Text to Sign" or replay_text is not None:
            try:
                self.player = SignPlayer()
                self.last_translation = text
                self.player.prepare(text)
                self.change_speed(self.speed.get())
                self.preview.configure(image="", text="Loading signs...")
                threading.Thread(target=self.embedded_worker, daemon=True).start()
            except Exception as e:
                self.log(str(e))
                self.finish()

        else:
            try:
                self.player = SignPlayer()
                self.change_speed(self.speed.get())
                seconds = int(self.duration.get())
                self.preview.configure(image="", text="Preparing microphone...")
                threading.Thread(target=self.speech_worker,
                                 args=(self.player, seconds), daemon=True).start()
            except Exception as e:
                self.log(str(e))
                self.finish()

    def speech_worker(self, player, seconds):
        def status(text):
            self.messages.put(("status", text))
        def receive(result):
            try:
                self.frames.get_nowait()
            except queue.Empty:
                pass
            self.frames.put_nowait(result)
        try:
            if self.stop_event.is_set():
                return
            text = player.listen(seconds=seconds, on_status=status)
            if self.stop_event.is_set():
                return
            if not text.strip():
                self.messages.put(("log", "No speech recognized. Try again."))
                return
            self.messages.put(("log", "Recognized speech: " + text))
            sequence = player.prepare(text)
            if self.stop_event.is_set():
                player.stop()
                return
            if not sequence:
                self.messages.put(("log", "No supported signs found."))
                return
            self.messages.put(("translation_text", text))
            player.play(on_frame=receive, on_status=status)
        except Exception as e:
            self.messages.put(("log", f"Speech error: {e}"))
        finally:
            self.messages.put(("finished", None))

    # ================= CAMERA WORKER =================

    def camera_worker(
        self, checkpoint, threshold, auto_speak, language
    ):

        cap = None
        engine = None

        try:

            started = time.perf_counter()
            self.messages.put(("status", "Opening camera..."))
            backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF] if sys.platform == "win32" else [cv2.CAP_ANY]
            first_frame = None
            for backend in backends:
                if self.stop_event.is_set():
                    return
                cap = cv2.VideoCapture(0, backend)
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    ok, first_frame = cap.read()
                    if ok and first_frame is not None:
                        break
                cap.release()
                cap = None
            if cap is None:
                raise RuntimeError("Unable to open webcam")
            camera_time = time.perf_counter() - started
            self.messages.put(("log", f"Camera ({cap.getBackendName()}): {camera_time:.2f}s"))
            if self.stop_event.is_set():
                return
            self.messages.put(("status", "Loading AI model..."))
            model_start = time.perf_counter()
            engine = RecognitionEngine(checkpoint, threshold)
            engine.auto_speak = auto_speak
            engine.speaker.set_language(language)
            self.engine = engine
            self.messages.put(("log", f"AI initialization: {time.perf_counter() - model_start:.2f}s"))
            if self.stop_event.is_set():
                return
            self.messages.put(("log", f"Startup total: {time.perf_counter() - started:.2f}s"))
            fps_start = time.perf_counter()
            fps_frames = 0

            self.messages.put(
                (
                    "log",
                    f"Loaded {engine.n_classes} classes"
                )
            )

            self.messages.put(
                ("camera_ready", None)
            )

            while not self.stop_event.is_set():

                self.handle_commands(engine)

                ok, frame = cap.read()

                if not ok:

                    raise RuntimeError(
                        "Camera frame unavailable"
                    )

                result = engine.process_frame(frame)
                fps_frames += 1
                elapsed = time.perf_counter() - fps_start
                if elapsed >= 5:
                    self.messages.put(("status", f"Camera Running | {fps_frames / elapsed:.1f} FPS"))
                    fps_start = time.perf_counter()
                    fps_frames = 0

                try:
                    self.frames.get_nowait()
                except queue.Empty:
                    pass

                self.frames.put_nowait(result)

        except Exception as e:

            self.messages.put(
                ("log", f"Error: {e}")
            )

        finally:

            if cap is not None:
                cap.release()

            try:

                if engine is not None:
                    engine.close()

            finally:

                self.engine = None

                self.messages.put(
                    ("finished", None)
                )

    # ================= CAMERA COMMANDS =================

    def handle_commands(self, engine):

        while True:

            try:

                command, value = (
                    self.commands.get_nowait()
                )

            except queue.Empty:

                break

            if command == "speak":

                engine.speak_sentence()

            elif command == "delete":

                engine.delete_last()

            elif command == "clear":

                engine.clear()

            elif command == "threshold":

                engine.set_threshold(value)

            elif command == "auto_speak":

                engine.auto_speak = bool(value)

            elif command == "language":
                engine.speaker.set_language(value)

    # ================= TRANSLATION WORKER =================

    def embedded_worker(self):
        def receive(result):
            try:
                self.frames.get_nowait()
            except queue.Empty:
                pass
            self.frames.put_nowait(result)
        try:
            self.player.play(on_frame=receive,
                on_status=lambda text: self.messages.put(("status", text)))
        except Exception as e:
            self.messages.put(("log", str(e)))
        finally:
            self.messages.put(("finished", None))

    def translation_worker(self, command):

        process = None

        try:

            if self.stop_event.is_set():
                return

            process = subprocess.Popen(
                command,
                cwd=str(BASE),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1
            )

            self.process = process

            if self.stop_event.is_set():
                process.terminate()

            self.messages.put(
                ("status", "Translation running")
            )

            for line in process.stdout:

                self.messages.put(
                    ("log", line.rstrip())
                )

            process.wait()

            if (
                process.returncode != 0
                and not self.stop_event.is_set()
            ):

                self.messages.put(
                    (
                        "log",
                        f"Process exited: {process.returncode}"
                    )
                )

        except Exception as e:

            self.messages.put(
                ("log", f"Error: {e}")
            )

        finally:

            if process is not None:

                if process.poll() is None:

                    process.terminate()

                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()

                if process.stdout:
                    process.stdout.close()

            self.process = None

            self.messages.put(
                ("finished", None)
            )

    # ================= UPDATE UI =================

    def update_ui(self):
        if not self.closing or self.running:
            self.after(40, self.update_ui)

        try:

            result = self.frames.get_nowait()

            frame = cv2.cvtColor(
                result["frame"],
                cv2.COLOR_BGR2RGB
            )

            image = Image.fromarray(frame)

            # Fit image inside the available panel.
            # Never allow the image to resize the layout.

            w = max(
                1,
                self.preview_container.winfo_width() - 8
            )

            h = max(
                1,
                self.preview_container.winfo_height() - 8
            )

            image.thumbnail((w, h))

            photo = ImageTk.PhotoImage(image, master=self)
            self.preview.configure(image=photo, text="")
            self.camera_image = photo

            if self.mode.get() in ("Text to Sign", "Speech to Sign"):
                self.preview_title.configure(text=f'{result["label"].upper()}  ({result["position"]}/{result["total"]})')
                self.progress.set(result["progress"])
                if self.running and not self.playback_ready and not self.stop_event.is_set():
                    self.playback_ready = True
                    self.refresh_playback_controls()
            else:
                label = result["label"]

                if not result["hand_present"] and not label:

                    label = "No hand detected"

                elif not label:

                    label = "Recognizing..."

                confidence = result["confidence"]
                display = (label, round(confidence, 3))
                if display != self.last_prediction_display:
                    self.prediction.configure(text=label)
                    self.confidence.configure(text=f"Confidence: {confidence:.1%}")
                    self.confidence_bar.set(confidence)
                    self.last_prediction_display = display

                self.set_sentence(
                    result["sentence"]
                )

        except queue.Empty:

            pass

        try:

            while True:

                kind, value = (
                    self.messages.get_nowait()
                )

                if kind == "log":

                    self.log(value)

                elif kind == "translation_text":
                    self.last_translation = value

                elif kind == "status":

                    if not self.stop_event.is_set():

                        self.status.configure(
                            text=value
                        )

                elif kind == "camera_ready":

                    if not self.stop_event.is_set():

                        self.status.configure(
                            text="Camera Running"
                        )

                        for button in self.sentence_buttons:

                            button.configure(
                                state="normal"
                            )

                elif kind == "finished":

                    self.finish()

        except queue.Empty:

            pass



    # ================= SENTENCE =================

    def set_sentence(self, text):

        current = self.sentence.get(
            "1.0", "end-1c"
        )

        if current == text:
            return

        self.sentence.configure(
            state="normal"
        )

        self.sentence.delete(
            "1.0", "end"
        )

        self.sentence.insert(
            "1.0", text
        )

        self.sentence.configure(
            state="disabled"
        )

    # ================= ACTIVITY LOG =================

    def log(self, text):

        self.output.configure(
            state="normal"
        )

        self.output.insert(
            "end", text + "\n"
        )

        self.output.see("end")

        self.output.configure(
            state="disabled"
        )

    # ================= STOP =================

    def stop(self):

        if not self.running:
            return

        self.stop_event.set()
        self.refresh_playback_controls()
        if self.player is not None:
            self.player.stop()

        self.stop_button.configure(
            state="disabled"
        )

        self.status.configure(
            text="Stopping..."
        )

        for button in self.sentence_buttons:

            button.configure(
                state="disabled"
            )

        process = self.process

        if process and process.poll() is None:

            try:
                process.terminate()
            except OSError:
                pass

    # ================= FINISH =================

    def finish(self):

        self.running = False
        self.playback_ready = False
        self.refresh_playback_controls()

        self.start_button.configure(
            state="normal"
        )

        self.stop_button.configure(
            state="disabled"
        )

        self.mode_selector.configure(
            state="normal"
        )

        self.model_selector.configure(
            state="normal"
        )

        for button in self.sentence_buttons:

            button.configure(
                state="disabled"
            )

        self.status.configure(
            text="Ready",
            text_color=GREEN
        )

        if self.mode.get() == "Sign to Speech":
            self.update_mode()
        else:
            self.status.configure(text="Stopped" if self.stop_event.is_set() else "Ready - see activity log for details")
        self.player = None

    # ================= CLOSE =================

    def close_app(self):
        self.closing = True
        self.stop_event.set()
        if self.player is not None:
            self.player.stop()
        if self.process and self.process.poll() is None:
            self.process.terminate()
        self.destroy()


# ================= MAIN =================

if __name__ == "__main__":

    app = HastaVaani()
    app.mainloop()
