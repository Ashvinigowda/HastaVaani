
import cv2
import json
import re
import time
import threading
import numpy as np

from pathlib import Path
from speech_grammar import correct_grammar


BASE = Path(__file__).resolve().parent
PORTABLE_PATH = BASE / "data" / "portable_sign_library.json"
ORIGINAL_PATH = BASE / "data" / "sign_library.json"

LIBRARY_PATH = (
    PORTABLE_PATH
    if PORTABLE_PATH.exists()
    else ORIGINAL_PATH
)


class SignPlayer:

    def __init__(self):

        if not LIBRARY_PATH.exists():
            raise FileNotFoundError(
                "Sign library not found"
            )

        with open(
            LIBRARY_PATH, "r", encoding="utf-8"
        ) as f:
            library = json.load(f)

        def resolve_paths(categories):
            return {
                label: [
                    str((BASE / p).resolve())
                    for p in paths
                    if (BASE / p).is_file()
                ]
                for label, paths in categories.items()
            }

        self.words = resolve_paths(library["words"])
        self.alphabets = resolve_paths(library["alphabets"])

        self.words = {
            k: v for k, v in self.words.items() if v
        }

        self.alphabets = {
            k: v for k, v in self.alphabets.items() if v
        }

        print("Using library:", LIBRARY_PATH)

        self.synonyms = {
            "hi": "hello",
            "hey": "hello",
            "thanks": "thank_you",
            "yeah": "yes",
            "nope": "no",
            "ok": "okay",
            "shop": "store_or_shop",
            "store": "store_or_shop",
            "street": "street_or_road",
            "road": "street_or_road",
            "neighbor": "neighbour"
        }

        self.sequence = []
        self.index = 0
        self.speed = 1.0

        self.paused = False
        self.playing = False

        self.stop_event = threading.Event()
        self.lock = threading.Lock()

        self.whisper_model = None

        self.pending_index = None

        print("Sign player ready")
        print("Word signs:", len(self.words))
        print("Alphabet signs:", len(self.alphabets))

    # ================= TEXT CONVERSION =================

    def text_to_signs(self, text):

        tokens = re.findall(
            r"[a-z0-9]+", text.lower()
        )

        sequence = []
        i = 0

        while i < len(tokens):

            matched = False

            # Match phrases such as good morning
            # and thank you before individual words.

            for length in range(
                min(4, len(tokens) - i), 0, -1
            ):

                phrase = "_".join(
                    tokens[i:i + length]
                )

                phrase = self.synonyms.get(
                    phrase, phrase
                )

                if phrase in self.words:

                    sequence.append(
                        ("word", phrase)
                    )

                    i += length
                    matched = True
                    break

            if matched:
                continue

            # Unknown words use fingerspelling.

            for letter in tokens[i].upper():

                if letter in self.alphabets:

                    sequence.append(
                        ("letter", letter)
                    )

                else:

                    sequence.append(
                        ("missing", letter)
                    )

            i += 1

        return sequence

    # ================= SPEECH RECOGNITION =================

    def listen(self, seconds=8, on_status=None):

        import sounddevice as sd
        import whisper

        if self.whisper_model is None:

            if on_status:
                on_status("Loading Whisper model...")

            self.whisper_model = whisper.load_model(
                "tiny.en",
                device="cpu"
            )

        if self.stop_event.is_set():
            return ""

        if on_status:
            on_status("Speak now...")

        sample_rate = 16000

        audio = sd.rec(
            int(seconds * sample_rate),
            samplerate=sample_rate,
            channels=1,
            dtype="float32"
        )

        deadline = time.monotonic() + seconds

        while time.monotonic() < deadline:

            if self.stop_event.wait(0.05):

                sd.stop()
                return ""

        sd.wait()

        if self.stop_event.is_set():
            return ""

        if on_status:
            on_status("Recognizing speech...")

        result = self.whisper_model.transcribe(
            audio.flatten(),
            fp16=False,
            language="en"
        )

        if self.stop_event.is_set():
            return ""

        text = result["text"].strip()

        print("Recognized speech:", text)

        return text

    # ================= PREPARE SEQUENCE =================

    def prepare(self, text):

        if self.playing:
            raise RuntimeError(
                "Stop current playback first"
            )

        self.original_text = text
        self.corrected_text = correct_grammar(text)

        print("Original text:", self.original_text)
        print("Corrected text:", self.corrected_text)

        self.sequence = self.text_to_signs(
            self.corrected_text
        )

        with self.lock:

            self.index = 0
            self.paused = False
            self.pending_index = None

        self.stop_event.clear()

        return self.sequence

    # ================= PLAYBACK CONTROLS =================

    def pause(self):

        with self.lock:
            self.paused = True

    def resume(self):

        with self.lock:
            self.paused = False

    def toggle_pause(self):

        with self.lock:

            self.paused = not self.paused

            return self.paused

    def stop(self):

        self.stop_event.set()

        with self.lock:
            self.paused = False

    def replay(self):

        with self.lock:

            self.pending_index = 0
            self.paused = False

    def next_sign(self):

        with self.lock:

            self.pending_index = min(
                self.index + 1,
                len(self.sequence)
            )

            self.paused = False

    def previous_sign(self):

        with self.lock:

            self.pending_index = max(
                0, self.index - 1
            )

            self.paused = False

    def set_speed(self, speed):

        with self.lock:

            self.speed = max(
                0.25, min(2.0, float(speed))
            )

    def interrupted(self):

        with self.lock:

            return (
                self.stop_event.is_set()
                or self.pending_index is not None
            )

    # ================= TIMING =================

    def wait(self, seconds):

        remaining = float(seconds)
        last = time.monotonic()

        while remaining > 0:

            if self.interrupted():
                return False

            if self.stop_event.wait(0.01):
                return False

            now = time.monotonic()

            with self.lock:

                paused = self.paused
                speed = self.speed

            if not paused:

                remaining -= (
                    now - last
                ) * speed

            last = now

        return True

    # ================= FRAME INFORMATION =================

    def emit_frame(
        self, frame, label, kind, on_frame
    ):

        if on_frame is None:
            return

        with self.lock:
            position = self.index + 1

        total = len(self.sequence)

        on_frame({
            "frame": frame,
            "label": label.replace("_", " "),
            "kind": kind,
            "position": position,
            "total": total,
            "progress": (
                position / total if total else 0
            )
        })

    # ================= MISSING SIGN =================

    def missing_frame(self, label):

        frame = np.zeros(
            (480, 640, 3),
            dtype=np.uint8
        )

        frame[:] = (25, 17, 11)

        cv2.putText(
            frame,
            str(label).upper()[:25],
            (40, 200),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "Sign unavailable",
            (40, 270),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (180, 180, 180),
            2
        )

        return frame

    def show_missing(self, label, on_frame):

        self.emit_frame(
            self.missing_frame(label),
            label,
            "Unavailable",
            on_frame
        )

        return self.wait(1.0)

    # ================= VIDEO PLAYBACK =================

    def play_video(self, label, on_frame):

        paths = self.words.get(label, [])

        for path in paths:

            if self.interrupted():
                return False

            if not Path(path).exists():
                continue

            cap = cv2.VideoCapture(str(path))

            if not cap.isOpened():

                cap.release()
                continue

            played = False

            try:

                fps = cap.get(
                    cv2.CAP_PROP_FPS
                )

                if not 1 <= fps <= 120:
                    fps = 30

                delay = 1.0 / fps

                while not self.interrupted():

                    ok, frame = cap.read()

                    if not ok:
                        break

                    played = True

                    self.emit_frame(
                        frame,
                        label,
                        "Word sign",
                        on_frame
                    )

                    if not self.wait(delay):
                        return False

            finally:

                cap.release()

            if played:
                return not self.interrupted()

        return self.show_missing(
            label, on_frame
        )

    # ================= ALPHABET PLAYBACK =================

    def show_letter(self, letter, on_frame):

        paths = self.alphabets.get(
            letter.upper(), []
        )

        for path in paths:

            if self.interrupted():
                return False

            if not Path(path).exists():
                continue

            image = cv2.imread(str(path))

            if image is None:
                continue

            self.emit_frame(
                image,
                letter,
                "Fingerspelling",
                on_frame
            )

            if not self.wait(0.9):
                return False

            # Keep the final sign visible.

            if self.index < len(self.sequence) - 1:

                blank = np.zeros_like(image)

                self.emit_frame(
                    blank,
                    letter,
                    "Fingerspelling",
                    on_frame
                )

                return self.wait(0.15)

            return not self.interrupted()

        return self.show_missing(
            letter, on_frame
        )

    # ================= MAIN PLAYBACK =================

    def play(
        self,
        on_frame=None,
        on_status=None
    ):

        if self.playing:
            return

        if not self.sequence:

            if on_status:
                on_status("No signs available")

            return

        self.playing = True

        try:

            if on_status:
                on_status("Playing sign sequence")

            while not self.stop_event.is_set():

                with self.lock:

                    if self.pending_index is not None:

                        self.index = self.pending_index
                        self.pending_index = None

                    index = self.index

                if index >= len(self.sequence):
                    break

                kind, label = self.sequence[index]

                if kind == "word":

                    completed = self.play_video(
                        label, on_frame
                    )

                elif kind == "letter":

                    completed = self.show_letter(
                        label, on_frame
                    )

                else:

                    completed = self.show_missing(
                        label, on_frame
                    )

                if completed:

                    with self.lock:

                        if self.pending_index is None:
                            self.index += 1

            if on_status:

                if self.stop_event.is_set():
                    on_status("Playback stopped")

                else:
                    on_status("Translation completed")

        finally:

            self.playing = False

    # ================= CLEANUP =================

    def close(self):

        self.stop()


# ================= BASIC TEST =================

if __name__ == "__main__":

    player = SignPlayer()

    text = input("Enter text: ")

    sequence = player.prepare(text)

    print("\nInput:", text)
    print("\nSign sequence:")

    for kind, label in sequence:

        print(
            f"{kind:10} : {label}"
        )

    print("\nTotal signs:", len(sequence))
    print("Sign player test completed.")
