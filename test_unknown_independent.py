import json
import csv
import numpy as np
import torch

from pathlib import Path
from collections import Counter
from models import SignNet
from config import SEQ_LEN, CAM_DIM, GLOVE_DIM

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
REPORTS = BASE / "evaluation"
REPORTS.mkdir(exist_ok=True)

print("Loading unknown samples...")

with np.load(DATA / "unknown_test_samples.npz") as dataset:
    C = dataset["cam"].astype(np.float32)

assert C.ndim == 3
assert C.shape[1:] == (SEQ_LEN, CAM_DIM)
assert len(C) > 0
assert np.isfinite(C).all()

G = np.zeros(
    (len(C), SEQ_LEN, GLOVE_DIM),
    dtype=np.float32
)

print("Total unknown samples:", len(C))
print("Camera shape:", C.shape)

# ============== LOAD MODEL ==============

checkpoint = torch.load(
    BASE / "models" / "camera_words_v3.pt",
    map_location="cpu",
    weights_only=False
)

classes = checkpoint["classes"]

model = SignNet(
    mode="camera",
    n_classes=len(classes)
)

model.load_state_dict(checkpoint["state"])
model.eval()

# ============== NORMALIZATION ==============

cm = np.asarray(
    checkpoint["cm"], dtype=np.float32
)

cs = np.asarray(
    checkpoint["cs"], dtype=np.float32
)

mask = np.any(
    C != 0,
    axis=-1,
    keepdims=True
)

C = np.where(
    mask,
    (C - cm) / np.maximum(cs, 1e-6),
    0
).astype(np.float32)

# ============== LOAD CALIBRATION ==============

with open(
    REPORTS / "word_calibration.json",
    "r"
) as f:

    calibration = json.load(f)

threshold = calibration["confidence_threshold"]
margin_threshold = calibration["margin_threshold"]

# ============== PREDICTIONS ==============

predictions = []
confidences = []
margins = []

print("\nRunning unknown sample predictions...")

with torch.inference_mode():

    for start in range(0, len(C), 32):

        end = start + 32

        logits = model(
            torch.tensor(G[start:end]),
            torch.tensor(C[start:end])
        )

        probabilities = torch.softmax(
            logits, dim=1
        )

        values, indices = torch.topk(
            probabilities,
            k=2,
            dim=1
        )

        predictions.extend(
            indices[:, 0].tolist()
        )

        confidences.extend(
            values[:, 0].tolist()
        )

        margins.extend(
            (values[:, 0] - values[:, 1]).tolist()
        )

predictions = np.array(predictions)
confidences = np.array(confidences)
margins = np.array(margins)

# ============== FILTER EVALUATION ==============

def evaluate(name, confidence, margin):

    accepted = (
        (confidences >= confidence)
        & (margins >= margin)
    )

    accepted_count = int(accepted.sum())
    rejected_count = len(C) - accepted_count

    print("\n" + "=" * 45)
    print(name)
    print("=" * 45)

    print("Confidence threshold:", confidence)
    print("Margin threshold:", margin)

    print("Accepted:", accepted_count)
    print("Rejected:", rejected_count)

    print(
        f"False acceptance rate: "
        f"{accepted.mean():.2%}"
    )

    print(
        f"Rejection rate: "
        f"{(~accepted).mean():.2%}"
    )

    return accepted


original = evaluate(
    "ORIGINAL MODEL",
    0.0,
    0.0
)

previous = evaluate(
    "PREVIOUS CONFIDENCE FILTER",
    0.75,
    0.0
)

calibrated = evaluate(
    "CALIBRATED FILTER",
    threshold,
    margin_threshold
)

# ============== CONFIDENCE ANALYSIS ==============

print("\nUNKNOWN SAMPLE CONFIDENCE")

print(
    f"Average confidence: "
    f"{confidences.mean():.2%}"
)

print(
    f"Maximum confidence: "
    f"{confidences.max():.2%}"
)

print(
    f"Minimum confidence: "
    f"{confidences.min():.2%}"
)

print("\nMOST FREQUENT FALSE PREDICTIONS")

counter = Counter(
    classes[predictions[i]]
    for i in range(len(C))
    if calibrated[i]
)

if counter:

    for label, count in counter.most_common(10):
        print(f"{label}: {count}")

else:

    print("No unknown samples accepted.")

# ============== SAVE REPORT ==============

report_path = REPORTS / "unknown_test_predictions.csv"

with open(
    report_path,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "Sample",
        "Predicted Word",
        "Confidence",
        "Margin",
        "Previous Filter Accepted",
        "Calibrated Filter Accepted"
    ])

    for i in range(len(C)):

        writer.writerow([
            i + 1,
            classes[predictions[i]],
            round(float(confidences[i]), 4),
            round(float(margins[i]), 4),
            bool(previous[i]),
            bool(calibrated[i])
        ])

print("\nEvaluation completed.")
print("Report saved to:", report_path)
