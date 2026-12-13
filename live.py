"""HastaVaani V3 - Real-time sign recognition.

Camera only:
    python live.py --glove none

Real glove (existing model):
    python live.py --glove serial --port COM3

Keys:
    s = speak sentence
    c = clear sentence
    q = quit
"""

import argparse
import collections
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from config import (
    SIGNS, SIGN_TEXT, SEQ_LEN, WINDOW_SEC,
    GLOVE_DIM, CAM_DIM, MODEL_DIR
)

from camera import HandTracker
from features import resample, resample_with_gaps
from glove_io import make_glove
from models import SignNet
from sentence import build_sentence
from speech import Speaker


# ================= ARGUMENTS =================

ap = argparse.ArgumentParser()

ap.add_argument(
    "--glove", default="none",
    choices=["none", "sim", "serial"]
)

ap.add_argument("--port", default=None)

ap.add_argument(
    "--model", default=None,
    choices=["glove", "camera", "fusion"]
)

ap.add_argument("--checkpoint", default=None)
ap.add_argument("--threshold", type=float, default=0.75)
ap.add_argument("--camera", type=int, default=0)

a = ap.parse_args()


# ================= LOAD MODEL =================

mode = a.model or (
    "fusion" if a.glove != "none" else "camera"
)

if a.checkpoint:
    model_path = Path(a.checkpoint)

elif mode == "camera":
    model_path = Path(MODEL_DIR) / "camera_words_v3.pt"

else:
    model_path = Path(MODEL_DIR) / f"{mode}.pt"

if not model_path.exists():
    raise FileNotFoundError(
        f"Model not found: {model_path}"
    )

print("Loading model:", model_path)

# Load only our own trusted model checkpoint
ck = torch.load(
    model_path,
    map_location="cpu",
    weights_only=False
)

classes = ck.get("classes", SIGNS)
n_classes = ck.get("n_classes", len(classes))

if len(classes) != n_classes:
    raise ValueError("Checkpoint class count mismatch")

if ck.get("mode", mode) != mode:
    raise ValueError("Checkpoint mode mismatch")

net = SignNet(
    mode=mode,
    n_classes=n_classes
)

net.load_state_dict(ck["state"])
net.eval()

gm = np.asarray(ck["gm"], dtype=np.float32)
gs = np.asarray(ck["gs"], dtype=np.float32)
cm = np.asarray(ck["cm"], dtype=np.float32)
cs = np.asarray(ck["cs"], dtype=np.float32)

print("Model loaded successfully!")
print("Mode:", mode)
print("Total classes:", n_classes)
print("Confidence threshold:", a.threshold)


# ================= NORMALIZATION =================

def norm(x, mean, std):

    mask = np.any(
        x != 0, axis=-1, keepdims=True
    )

    std = np.maximum(std, 1e-6)

    return np.where(
        mask,
        (x - mean) / std,
        0
    ).astype(np.float32)


def display_word(label):

    return SIGN_TEXT.get(
        label,
        label.replace("_", " ")
    )


# ================= CAMERA SETUP =================

cap = cv2.VideoCapture(a.camera)

if not cap.isOpened():
    raise RuntimeError("Unable to open webcam")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

tracker = HandTracker()

glove = make_glove(a.glove, a.port)
glove.start()

speaker = Speaker()


# ================= VARIABLES =================

buf = collections.deque()
recent = collections.deque(maxlen=3)

words = []

last_word = None
frame_i = 0

label = ""
conf = 0.0

no_hand_since = None

print("\nHastaVaani is running!")
print("Press S to speak, C to clear, Q to quit.")


# ================= LIVE RECOGNITION =================

try:

    while True:

        ok, frame = cap.read()

        if not ok:
            print("Camera frame unavailable")
            break

        now = time.monotonic()

        # Extract landmarks from the original frame
        feat, res = tracker.process(frame)

        tracker.draw(frame, res)

        # Mirror only the displayed image
        frame = cv2.flip(frame, 1)

        hand_present = feat is not None

        if hand_present:

            no_hand_since = None

        else:

            if no_hand_since is None:
                no_hand_since = now

            if now - no_hand_since >= 0.6:
                last_word = None
                recent.clear()

        cam_feature = (
            feat if hand_present
            else np.zeros(CAM_DIM, np.float32)
        )

        glove_feature = (
            np.zeros(GLOVE_DIM, np.float32)
            if a.glove == "none"
            else glove.latest()
        )

        buf.append((
            now,
            cam_feature,
            hand_present,
            glove_feature
        ))

        while buf and now - buf[0][0] > WINDOW_SEC:
            buf.popleft()

        frame_i += 1

        # Predict once every four frames

        if frame_i % 4 == 0 and len(buf) >= 12:

            present = np.array([
                b[2] for b in buf
            ])

            camera_ready = (
                hand_present
                and present.mean() >= 0.5
            )

            glove_ready = (
                a.glove != "none"
                and np.any(glove_feature)
            )

            ready = (
                camera_ready if mode == "camera"
                else glove_ready if mode == "glove"
                else camera_ready or glove_ready
            )

            if ready:

                cam = resample_with_gaps(
                    np.array([b[1] for b in buf]),
                    present,
                    SEQ_LEN
                ) if camera_ready else np.zeros(
                    (SEQ_LEN, CAM_DIM), np.float32
                )

                gl = resample(
                    np.array([b[3] for b in buf]),
                    SEQ_LEN
                )

                cam_tensor = torch.tensor(
                    norm(cam[None], cm, cs)
                )

                glove_tensor = torch.tensor(
                    norm(gl[None], gm, gs)
                )

                with torch.inference_mode():

                    logits = net(
                        glove_tensor,
                        cam_tensor
                    )

                    p = torch.softmax(
                        logits, dim=1
                    )[0]

                conf = float(p.max())
                idx = int(p.argmax())

                predicted = classes[idx]

                label = (
                    predicted
                    if conf >= a.threshold
                    else ""
                )

                recent.append(label)

                stable = (
                    len(recent) == 3
                    and len(set(recent)) == 1
                    and label != ""
                )

                if label == "idle":

                    last_word = None

                elif stable and label != last_word:

                    words.append(label)

                    last_word = label

                    spoken = display_word(label)

                    print(
                        f"Detected: {spoken} "
                        f"| Confidence: {conf:.2%}"
                    )

                    speaker.say(spoken)

            else:

                label = "no hand"
                conf = 0.0
                recent.clear()

        # ================= SENTENCE =================

        if mode == "camera" and n_classes == 141:

            sentence = " ".join(
                display_word(w) for w in words
            )

        else:

            sentence = build_sentence(words)

        # ================= DISPLAY =================

        h, w = frame.shape[:2]

        cv2.rectangle(
            frame, (0, 0), (w, 115),
            (25, 25, 25), -1
        )

        cv2.putText(
            frame,
            f"HastaVaani | {n_classes} signs",
            (15, 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65, (255, 255, 255), 2
        )

        shown = (
            display_word(label)
            if label not in ("", "idle")
            else "Recognizing..."
        )

        cv2.putText(
            frame,
            shown,
            (15, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9, (0, 255, 0), 2
        )

        cv2.putText(
            frame,
            f"Confidence: {conf:.1%}",
            (15, 98),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (200, 200, 200), 1
        )

        # Confidence progress bar

        bar_width = int((w - 30) * conf)

        cv2.rectangle(
            frame,
            (15, 107),
            (w - 15, 112),
            (80, 80, 80), -1
        )

        cv2.rectangle(
            frame,
            (15, 107),
            (15 + bar_width, 112),
            (0, 255, 0), -1
        )

        # Sentence display

        cv2.rectangle(
            frame,
            (0, h - 85),
            (w, h),
            (25, 25, 25), -1
        )

        cv2.putText(
            frame,
            "Sentence: " + sentence[-48:],
            (15, h - 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (255, 255, 255), 1
        )

        cv2.putText(
            frame,
            "S: Speak | C: Clear | Q: Quit",
            (15, h - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (180, 180, 180), 1
        )

        cv2.imshow("HastaVaani V3", frame)

        # ================= KEYBOARD =================

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("c"):
            words.clear()
            recent.clear()
            buf.clear()
            last_word = None
            label = ""
            conf = 0.0

        elif key == ord("s"):
            if sentence:
                speaker.say(sentence)

        if a.glove == "sim":

            if key == ord("x"):
                glove.set_sign(0)

            elif ord("1") <= key <= ord("9"):
                glove.set_sign(key - ord("0"))

            elif key == ord("0"):
                glove.set_sign(10)

finally:

    glove.stop()
    tracker.close()
    cap.release()
    cv2.destroyAllWindows()

    print("HastaVaani stopped.")
