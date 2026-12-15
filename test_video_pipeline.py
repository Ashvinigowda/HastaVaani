
import cv2
import numpy as np
import torch
import pandas as pd

from pathlib import Path
from camera import HandTracker
from models import SignNet
from features import resample_with_gaps
from config import SEQ_LEN, CAM_DIM, GLOVE_DIM

torch.set_num_threads(2)

ROOT = Path("../include_extracted")
MODEL_PATH = "models/camera_words_v3.pt"

NUM_VIDEOS = 30

# Load dataset and test split
data = np.load(
    "data/words_dataset_v3.npz",
    allow_pickle=True
)

splits = np.load("data/words_splits_v3.npz")

X = data["cam"]
Y = data["y"]
sources = data["source"]
origins = data["origin"]

test_indices = splits["test"]

include_indices = [
    int(i) for i in test_indices
    if origins[i] == "INCLUDE"
]

# Select reproducible random test samples
rng = np.random.default_rng(42)

selected = rng.choice(
    include_indices,
    size=min(NUM_VIDEOS, len(include_indices)),
    replace=False
)

# Load model
ck = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=False
)

classes = ck["classes"]

model = SignNet(
    mode="camera",
    n_classes=len(classes)
)

model.load_state_dict(ck["state"])
model.eval()

cm = np.asarray(ck["cm"], dtype=np.float32)
cs = np.asarray(ck["cs"], dtype=np.float32)

static_tracker = HandTracker(static=True)


def predict(seq):

    if seq is None:
        return "REJECTED", 0.0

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

    glove = torch.zeros(
        (1, SEQ_LEN, GLOVE_DIM),
        dtype=torch.float32
    )

    with torch.inference_mode():

        logits = model(
            glove,
            torch.from_numpy(cam)
        )

        probs = torch.softmax(
            logits, dim=1
        )[0]

        conf, idx = probs.max(dim=0)

    return classes[int(idx)], float(conf)


def enhance_frame(frame):

    lab = cv2.cvtColor(
        frame, cv2.COLOR_BGR2LAB
    )

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    l = clahe.apply(l)

    return cv2.cvtColor(
        cv2.merge((l, a, b)),
        cv2.COLOR_LAB2BGR
    )


def resize_frame(frame, max_size):

    h, w = frame.shape[:2]

    scale = min(
        1.0, max_size / max(h, w)
    )

    if scale < 1:

        frame = cv2.resize(
            frame,
            (
                int(w * scale),
                int(h * scale)
            )
        )

    return frame


def extract_video(path, mode):

    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():

        cap.release()
        return None, 0.0

    total = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if total < 5:

        cap.release()
        return None, 0.0

    indices = set(
        np.linspace(
            0,
            total - 1,
            min(90, total),
            dtype=int
        ).tolist()
    )

    tracker = HandTracker()

    feats = []
    present = []

    frame_idx = 0

    try:

        while True:

            ok = cap.grab()

            if not ok:
                break

            if frame_idx in indices:

                ok, frame = cap.retrieve()

                feat = None

                if ok:

                    if mode == "training":

                        frame = resize_frame(
                            frame, 960
                        )

                    else:

                        frame = resize_frame(
                            frame, 640
                        )

                    feat, _ = tracker.process(
                        frame
                    )

                    if (
                        feat is None
                        and mode == "training"
                    ):

                        enhanced = enhance_frame(
                            frame
                        )

                        feat, _ = (
                            static_tracker.process(
                                enhanced
                            )
                        )

                detected = feat is not None

                present.append(detected)

                feats.append(
                    feat if detected
                    else np.zeros(
                        CAM_DIM,
                        dtype=np.float32
                    )
                )

            frame_idx += 1

    finally:

        cap.release()
        tracker.close()

    if not present:
        return None, 0.0

    quality = float(np.mean(present))

    if quality < 0.5 or sum(present) < 5:

        return None, quality

    seq = resample_with_gaps(
        np.asarray(feats),
        np.asarray(present),
        SEQ_LEN
    )

    if not np.isfinite(seq).all():

        return None, quality

    return seq, quality


results = []

print("Model loaded")
print("Classes:", len(classes))
print("Videos selected:", len(selected))

try:

    for n, idx in enumerate(selected, 1):

        path = ROOT / str(sources[idx])

        actual = classes[int(Y[idx])]

        print(
            f"\n[{n}/{len(selected)}] "
            f"Actual: {actual}",
            flush=True
        )

        if not path.exists():

            print("Video missing:", path)
            continue

        # A: Existing stored landmarks
        pred_a, conf_a = predict(X[idx])

        # B: Reproduce training preprocessing
        seq_b, quality_b = extract_video(
            path, "training"
        )

        pred_b, conf_b = predict(seq_b)

        # C: Webcam-style preprocessing
        seq_c, quality_c = extract_video(
            path, "webcam"
        )

        pred_c, conf_c = predict(seq_c)

        print(
            f"Stored: {pred_a} "
            f"({conf_a:.1%})"
        )

        print(
            f"Training: {pred_b} "
            f"({conf_b:.1%}) | "
            f"Detection: {quality_b:.1%}"
        )

        print(
            f"Webcam: {pred_c} "
            f"({conf_c:.1%}) | "
            f"Detection: {quality_c:.1%}"
        )

        results.append({

            "Sample": idx,
            "Source": str(sources[idx]),
            "Actual": actual,

            "Stored prediction": pred_a,
            "Stored confidence": conf_a,

            "Training prediction": pred_b,
            "Training confidence": conf_b,
            "Training detection": quality_b,

            "Webcam prediction": pred_c,
            "Webcam confidence": conf_c,
            "Webcam detection": quality_c

        })

except KeyboardInterrupt:

    print("\nEvaluation interrupted.")

finally:

    static_tracker.close()

if not results:

    raise SystemExit("No videos evaluated.")

df = pd.DataFrame(results)

Path("evaluation").mkdir(exist_ok=True)

df.to_csv(
    "evaluation/video_pipeline_results.csv",
    index=False
)

print("\n" + "=" * 55)
print("VIDEO PIPELINE RESULTS")
print("=" * 55)

print("Selected:", len(selected))
print("Evaluated:", len(df))

for name in ["Stored", "Training", "Webcam"]:

    pred = df[name + " prediction"]
    conf = df[name + " confidence"]

    correct = pred == df["Actual"]

    accepted = (
        (conf >= 0.80)
        & (pred != "REJECTED")
    )

    print(f"\n{name} pipeline")

    print(f"Accuracy: {correct.mean():.2%}")
    print(f"Coverage: {accepted.mean():.2%}")

    if accepted.any():

        print(
            "Accepted accuracy:",
            f"{correct[accepted].mean():.2%}"
        )

    print(
        "Rejected extraction:",
        int((pred == "REJECTED").sum())
    )

print(
    "\nTraining vs stored agreement:",
    f"{(df['Training prediction'] == df['Stored prediction']).mean():.2%}"
)

print(
    "Webcam vs stored agreement:",
    f"{(df['Webcam prediction'] == df['Stored prediction']).mean():.2%}"
)

print("\nResults saved successfully.")
