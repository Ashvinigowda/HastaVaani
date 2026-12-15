
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"] = "3"

import cv2
import json
import torch
import numpy as np
import pandas as pd

from pathlib import Path
from collections import deque

from camera import HandTracker
from models import SignNet
from features import resample_with_gaps
from config import SEQ_LEN, CAM_DIM, GLOVE_DIM

torch.set_num_threads(2)

ROOT = Path("../include_extracted")

MODEL_PATH = "models/camera_words_v3.pt"

WINDOWS = [1.0, 1.5, 2.0, 2.5, 3.0]

TARGET_FPS = 20

THRESHOLD = 0.80
MARGIN_THRESHOLD = 0.0

REQUIRED_PREDICTIONS = 3
STABLE_DURATION = 0.6
COOLDOWN = 0.8
RELEASE_DURATION = 0.6

# Load calibration settings

calibration = Path(
    "evaluation/word_calibration.json"
)

if calibration.exists():

    with open(calibration, "r") as f:
        settings = json.load(f)

    THRESHOLD = float(
        settings["confidence_threshold"]
    )

    MARGIN_THRESHOLD = float(
        settings["margin_threshold"]
    )

# Reuse previous test videos

videos = pd.read_csv(
    "evaluation/video_pipeline_results.csv"
)

# Load model

ck = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=False
)

classes = list(ck["classes"])

model = SignNet(
    mode="camera",
    n_classes=len(classes)
)

model.load_state_dict(ck["state"])
model.eval()

cm = np.asarray(ck["cm"], dtype=np.float32)
cs = np.asarray(ck["cs"], dtype=np.float32)

glove = torch.zeros(
    (1, SEQ_LEN, GLOVE_DIM),
    dtype=torch.float32
)


def predict(features, present):

    seq = resample_with_gaps(
        np.asarray(features),
        np.asarray(present),
        SEQ_LEN
    )

    cam = seq[None].astype(np.float32)

    mask = np.any(
        cam != 0,
        axis=-1,
        keepdims=True
    )

    cam = np.where(
        mask,
        (cam - cm) / np.maximum(cs, 1e-6),
        0
    ).astype(np.float32)

    with torch.inference_mode():

        logits = model(
            glove,
            torch.from_numpy(cam)
        )

        probs = torch.softmax(
            logits, dim=1
        )[0]

        values, indices = torch.topk(
            probs, k=2
        )

    label = classes[int(indices[0])]

    confidence = float(values[0])

    margin = float(
        values[0] - values[1]
    )

    return label, confidence, margin


# Extract frames using webcam-style processing

def extract_video(path):

    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():

        cap.release()
        return []

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0

    tracker = HandTracker()

    frames = []

    frame_index = 0
    next_time = 0.0

    try:

        while True:

            ok, frame = cap.read()

            if not ok:
                break

            now = frame_index / fps

            frame_index += 1

            if now + 1e-6 < next_time:
                continue

            while next_time <= now + 1e-6:
                next_time += 1 / TARGET_FPS

            h, w = frame.shape[:2]

            scale = min(
                1.0, 640 / max(h, w)
            )

            if scale < 1:

                frame = cv2.resize(
                    frame,
                    (
                        int(w * scale),
                        int(h * scale)
                    )
                )

            feat, _ = tracker.process(frame)

            present = feat is not None

            if not present:

                feat = np.zeros(
                    CAM_DIM,
                    dtype=np.float32
                )

            frames.append(
                (now, feat, present)
            )

    finally:

        cap.release()
        tracker.close()

    return frames


# Simulate existing recognition engine

def simulate(frames, window, actual):

    buffer = deque()

    recent = deque(
        maxlen=REQUIRED_PREDICTIONS
    )

    candidate = None
    candidate_since = None

    last_prediction_time = None

    last_word = None
    last_accept = float("-inf")

    no_hand_since = None

    accepted = []

    raw_correct = False
    threshold_correct = False

    best_correct_confidence = 0.0

    def reset_stability():

        nonlocal candidate
        nonlocal candidate_since
        nonlocal last_prediction_time

        recent.clear()

        candidate = None
        candidate_since = None
        last_prediction_time = None

    for frame_count, item in enumerate(
        frames, 1
    ):

        now, feat, present = item

        if present:

            no_hand_since = None

        else:

            reset_stability()

            if no_hand_since is None:
                no_hand_since = now

            if (
                now - no_hand_since
                >= RELEASE_DURATION
            ):

                last_word = None
                buffer.clear()

        buffer.append(item)

        while (
            buffer
            and now - buffer[0][0] > window
        ):

            buffer.popleft()

        if (
            frame_count % 4 != 0
            or len(buffer) < 12
            or not present
        ):

            continue

        features = [
            b[1] for b in buffer
        ]

        presence = np.asarray([
            b[2] for b in buffer
        ])

        duration = now - buffer[0][0]

        if (
            presence.mean() < 0.5
            or duration < window * 0.5
        ):

            reset_stability()
            continue

        label, conf, margin = predict(
            features, presence
        )

        if label == actual:

            raw_correct = True

            best_correct_confidence = max(
                best_correct_confidence,
                conf
            )

        if (
            conf < THRESHOLD
            or margin < MARGIN_THRESHOLD
        ):

            reset_stability()
            continue

        if label == "idle":

            last_word = None
            reset_stability()
            continue

        if label == actual:
            threshold_correct = True

        if (
            last_prediction_time is not None
            and now - last_prediction_time > 1.0
        ):

            reset_stability()

        last_prediction_time = now

        if label != candidate:

            recent.clear()

            candidate = label
            candidate_since = now

        recent.append(label)

        consistent = (
            len(recent)
            == REQUIRED_PREDICTIONS
            and len(set(recent)) == 1
        )

        stable = (
            now - candidate_since
            >= STABLE_DURATION
        )

        if not consistent or not stable:
            continue

        if label == last_word:
            continue

        if now - last_accept < COOLDOWN:
            continue

        accepted.append({
            "label": label,
            "confidence": conf,
            "time": now
        })

        last_word = label
        last_accept = now

    accepted_labels = [
        item["label"] for item in accepted
    ]

    return {

        "Raw correct": raw_correct,

        "Threshold correct": threshold_correct,

        "Accepted correct": (
            actual in accepted_labels
        ),

        "Clean recognition": (
            accepted_labels == [actual]
        ),

        "Wrong accepted": sum(
            label != actual
            for label in accepted_labels
        ),

        "No output": (
            len(accepted_labels) == 0
        ),

        "Best correct confidence": (
            best_correct_confidence
        ),

        "Accepted words": (
            " | ".join(accepted_labels)
            if accepted_labels
            else "NONE"
        )
    }


results = []

print("Model loaded")
print("Classes:", len(classes))
print("Videos:", len(videos))
print("Target FPS:", TARGET_FPS)
print("Confidence threshold:", THRESHOLD)
print("Window durations:", WINDOWS)

try:

    for n, (_, row) in enumerate(
        videos.iterrows(), 1
    ):

        path = ROOT / str(row["Source"])

        actual = str(row["Actual"])

        print(
            f"\n[{n}/{len(videos)}] "
            f"Actual: {actual}",
            flush=True
        )

        frames = extract_video(path)

        if not frames:

            print("Video extraction failed")
            continue

        print(
            f"Duration: {frames[-1][0]:.2f}s | "
            f"Frames: {len(frames)}"
        )

        for window in WINDOWS:

            result = simulate(
                frames,
                window,
                actual
            )

            result.update({

                "Sample": row["Sample"],

                "Actual": actual,

                "Window": window,

                "Video duration": frames[-1][0]

            })

            results.append(result)

            print(
                f"Window {window:.1f}s | "
                f"Raw correct: "
                f"{result['Raw correct']} | "
                f"Output: "
                f"{result['Accepted words']}",
                flush=True
            )

except KeyboardInterrupt:

    print("\nEvaluation interrupted.")

if not results:

    raise SystemExit("No results generated.")

df = pd.DataFrame(results)

Path("evaluation").mkdir(exist_ok=True)

df.to_csv(
    "evaluation/sliding_window_details.csv",
    index=False
)

summary = []

for window in WINDOWS:

    group = df[df["Window"] == window]

    if group.empty:
        continue

    summary.append({

        "Window (s)": window,

        "Videos": len(group),

        "Raw correct (%)":
            group["Raw correct"].mean() * 100,

        "Threshold correct (%)":
            group["Threshold correct"].mean() * 100,

        "Accepted correct (%)":
            group["Accepted correct"].mean() * 100,

        "Clean recognition (%)":
            group["Clean recognition"].mean() * 100,

        "No output (%)":
            group["No output"].mean() * 100,

        "Wrong words":
            group["Wrong accepted"].sum()

    })

report = pd.DataFrame(summary)

report.to_csv(
    "evaluation/sliding_window_summary.csv",
    index=False
)

print("\n" + "=" * 65)
print("SLIDING WINDOW EVALUATION")
print("=" * 65)

print(
    report.round(2).to_string(index=False)
)

print("\nResults saved successfully.")
