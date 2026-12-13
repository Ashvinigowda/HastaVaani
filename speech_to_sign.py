
"""HastaVaani - Speech and text to Indian Sign Language."""

import argparse
import json
import re
import textwrap
from pathlib import Path

import cv2
import numpy as np


# ================= CONFIGURATION =================

BASE = Path(__file__).resolve().parent
LIBRARY_PATH = BASE / "data" / "sign_library.json"

WINDOW = "HastaVaani - Speech to Sign"

WIDTH = 800
HEIGHT = 600

with open(LIBRARY_PATH, encoding="utf-8") as f:
    library = json.load(f)

WORDS = library["words"]
ALPHABETS = library["alphabets"]

SYNONYMS = {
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

whisper_model = None


# ================= TEXT PROCESSING =================

def text_to_signs(text):

    tokens = re.findall(r"[a-z0-9]+", text.lower())

    result = []
    i = 0

    while i < len(tokens):

        matched = False

        # Match multi-word signs first
        # Example: good morning, thank you

        for length in range(min(4, len(tokens) - i), 0, -1):

            phrase = "_".join(tokens[i:i + length])
            phrase = SYNONYMS.get(phrase, phrase)

            if phrase in WORDS:

                result.append(("word", phrase))
                i += length
                matched = True
                break

        if matched:
            continue

        # Fingerspell unsupported words

        for char in tokens[i].upper():

            if char in ALPHABETS:
                result.append(("letter", char))

            else:
                result.append(("missing", char))

        i += 1

    return result


# ================= DISPLAY =================

def make_screen(frame, label, kind, progress):

    canvas = np.full(
        (HEIGHT, WIDTH, 3), 22, dtype=np.uint8
    )

    cv2.putText(
        canvas, "HastaVaani | Speech to Sign",
        (20, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75, (255, 255, 255), 2
    )

    if frame is not None:

        h, w = frame.shape[:2]

        scale = min(
            (WIDTH - 30) / w,
            (HEIGHT - 180) / h
        )

        resized = cv2.resize(
            frame,
            (max(1, int(w * scale)),
             max(1, int(h * scale)))
        )

        rh, rw = resized.shape[:2]

        x = (WIDTH - rw) // 2
        y = 55 + (HEIGHT - 180 - rh) // 2

        canvas[y:y + rh, x:x + rw] = resized

    else:

        cv2.putText(
            canvas, "Sign media unavailable",
            (160, 280),
            cv2.FONT_HERSHEY_SIMPLEX,
            1, (0, 180, 255), 2
        )

    shown = label.replace("_", " ").upper()

    for i, line in enumerate(textwrap.wrap(shown, 30)):

        cv2.putText(
            canvas, line,
            (25, 505 + i * 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            1, (0, 255, 120), 2
        )

    cv2.putText(
        canvas,
        f"{kind} | {progress} | Q: Quit",
        (25, HEIGHT - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6, (200, 200, 200), 1
    )

    cv2.imshow(WINDOW, canvas)


def wait_display(ms):

    return cv2.waitKey(ms) & 0xFF != ord("q")


# ================= VIDEO PLAYBACK =================

def play_video(label, progress):

    for path in WORDS.get(label, []):

        if not Path(path).exists():
            continue

        cap = cv2.VideoCapture(path)

        ok, frame = cap.read()

        if not ok:
            cap.release()
            continue

        fps = cap.get(cv2.CAP_PROP_FPS)

        delay = (
            max(1, int(1000 / fps))
            if 1 <= fps <= 120 else 33
        )

        try:

            while ok:

                make_screen(
                    frame, label,
                    "Word sign", progress
                )

                if not wait_display(delay):
                    return False

                ok, frame = cap.read()

        finally:
            cap.release()

        return True

    make_screen(None, label, "Missing video", progress)

    return wait_display(1000)


# ================= FINGERSPELLING =================

def show_letter(letter, progress):

    for path in ALPHABETS.get(letter, []):

        image = cv2.imread(path)

        if image is None:
            continue

        make_screen(
            image, letter,
            "Fingerspelling", progress
        )

        if not wait_display(900):
            return False

        # Brief gap between letters
        cv2.imshow(
            WINDOW,
            np.full((HEIGHT, WIDTH, 3), 22, np.uint8)
        )

        return wait_display(150)

    make_screen(None, letter, "Missing image", progress)

    return wait_display(1000)


# ================= SPEECH RECOGNITION =================

def listen(seconds=5):

    global whisper_model

    import sounddevice as sd
    import whisper

    if whisper_model is None:

        print("Loading Whisper model...")

        whisper_model = whisper.load_model(
            "tiny.en", device="cpu"
        )

    print(f"\nSpeak now for {seconds} seconds...")

    audio = sd.rec(
        int(seconds * 16000),
        samplerate=16000,
        channels=1,
        dtype="float32"
    )

    sd.wait()

    print("Processing speech...")

    result = whisper_model.transcribe(
        audio.flatten(),
        fp16=False,
        language="en"
    )

    return result["text"].strip()


# ================= TRANSLATION =================

def translate(text):

    print("\nInput:", text)

    signs = text_to_signs(text)

    if not signs:

        print("No signs found.")
        return

    print("\nSign sequence:")

    for kind, label in signs:
        print(f"{kind}: {label}")

    try:

        for i, (kind, label) in enumerate(signs, 1):

            progress = f"{i}/{len(signs)}"

            if kind == "word":

                running = play_video(label, progress)

            elif kind == "letter":

                running = show_letter(label, progress)

            else:

                make_screen(
                    None, label,
                    "Unsupported character", progress
                )

                running = wait_display(1000)

            if not running:
                break

    finally:

        cv2.destroyAllWindows()


# ================= MAIN =================

if __name__ == "__main__":

    ap = argparse.ArgumentParser()

    ap.add_argument("--text", default=None)
    ap.add_argument("--mic", action="store_true")
    ap.add_argument("--seconds", type=int, default=5)

    args = ap.parse_args()

    print("HastaVaani - Speech to Sign")
    print("Word signs:", len(WORDS))
    print("Alphabet and number signs:", len(ALPHABETS))

    if args.mic:

        text = listen(args.seconds)

    elif args.text is not None:

        text = args.text

    else:

        text = input("Enter a sentence: ")

    translate(text)

    print("\nTranslation completed.")
