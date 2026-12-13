
import json
import csv
import numpy as np
import torch

from pathlib import Path
from models import SignNet
from config import SEQ_LEN, CAM_DIM, GLOVE_DIM

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
REPORTS = BASE / "evaluation"

REPORTS.mkdir(exist_ok=True)

# ============== LOAD KNOWN SAMPLES ==============

print("Loading known validation samples...")

with np.load(DATA / "words_dataset_v3.npz") as dataset:

    with np.load(DATA / "words_splits_v3.npz") as splits:

        val_idx = splits["val"]

        assert not set(val_idx) & set(splits["test"])
        assert not set(val_idx) & set(splits["train"])

    known_cam = dataset["cam"][val_idx].astype(np.float32)
    known_y = dataset["y"][val_idx].astype(int)

# ============== LOAD UNKNOWN SAMPLES ==============

print("Loading unknown samples...")

with np.load(DATA / "unknown_samples.npz") as dataset:

    unknown_cam = dataset["cam"].astype(np.float32)

print("Known samples:", len(known_cam))
print("Unknown samples:", len(unknown_cam))

for C in [known_cam, unknown_cam]:

    assert len(C) > 0
    assert C.shape[1:] == (SEQ_LEN, CAM_DIM)
    assert np.isfinite(C).all()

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

cm = np.asarray(
    checkpoint["cm"], dtype=np.float32
)

cs = np.asarray(
    checkpoint["cs"], dtype=np.float32
)

# ============== PREDICTION FUNCTION ==============

def predict(C):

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

    G = np.zeros(
        (len(C), SEQ_LEN, GLOVE_DIM),
        dtype=np.float32
    )

    predictions = []
    confidences = []
    margins = []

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
                probabilities, k=2, dim=1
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

    return (
        np.array(predictions),
        np.array(confidences),
        np.array(margins)
    )


print("\nPredicting known samples...")

known_pred, known_conf, known_margin = predict(
    known_cam
)

print("Predicting unknown samples...")

unknown_pred, unknown_conf, unknown_margin = predict(
    unknown_cam
)

known_correct = known_pred == known_y

# ============== THRESHOLD EVALUATION ==============

def evaluate(threshold, margin):

    known_accepted = (
        (known_conf >= threshold)
        & (known_margin >= margin)
    )

    unknown_accepted = (
        (unknown_conf >= threshold)
        & (unknown_margin >= margin)
    )

    accepted_count = int(known_accepted.sum())

    if accepted_count == 0:
        return None

    return {
        "confidence_threshold": float(threshold),
        "margin_threshold": float(margin),

        "known_accuracy": float(
            known_correct[known_accepted].mean()
        ),

        "known_coverage": float(
            known_accepted.mean()
        ),

        "known_accepted": accepted_count,

        "known_correct": int(
            known_correct[known_accepted].sum()
        ),

        "known_wrong": int(
            (~known_correct[known_accepted]).sum()
        ),

        "unknown_rejection": float(
            (~unknown_accepted).mean()
        ),

        "unknown_accepted": int(
            unknown_accepted.sum()
        ),

        "unknown_rejected": int(
            (~unknown_accepted).sum()
        )
    }


def print_result(r):

    print(
        f"Confidence: {r['confidence_threshold']:.2f} | "
        f"Margin: {r['margin_threshold']:.2f} | "
        f"Accuracy: {r['known_accuracy']:.2%} | "
        f"Coverage: {r['known_coverage']:.2%} | "
        f"Rejection: {r['unknown_rejection']:.2%}"
    )


# ============== GRID SEARCH ==============

confidence_thresholds = [
    round(x / 100, 2)
    for x in range(50, 96)
]

margin_thresholds = [
    round(x / 100, 2)
    for x in range(0, 81, 5)
]

results = []

print("\nOptimizing thresholds...")

for threshold in confidence_thresholds:

    for margin in margin_thresholds:

        result = evaluate(threshold, margin)

        if result is not None:
            results.append(result)

print("Combinations evaluated:", len(results))

# ============== BASELINE COMPARISON ==============

print("\nPREVIOUS CONFIDENCE FILTER")
print_result(evaluate(0.75, 0.0))

print("\nCURRENT CALIBRATED FILTER")
print_result(evaluate(0.60, 0.50))

# ============== OPTIMIZATION TARGETS ==============

MIN_ACCURACY = 0.90
MIN_COVERAGE = 0.65
MIN_REJECTION = 0.85

eligible = [
    r for r in results
    if r["known_accuracy"] >= MIN_ACCURACY
    and r["known_coverage"] >= MIN_COVERAGE
    and r["unknown_rejection"] >= MIN_REJECTION
]

eligible.sort(
    key=lambda r: (
        r["known_coverage"],
        r["unknown_rejection"],
        r["known_accuracy"]
    ),
    reverse=True
)

print("\nTARGETS")
print("Known accuracy: >= 90%")
print("Known coverage: >= 65%")
print("Unknown rejection: >= 85%")

print("\nConfigurations meeting all targets:", len(eligible))

# ============== SAVE ALL RESULTS ==============

csv_path = REPORTS / "joint_optimization_results.csv"

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(results[0].keys())
    )

    writer.writeheader()
    writer.writerows(results)

# ============== SELECT BEST CONFIGURATION ==============

if eligible:

    best = eligible[0]

    print("\nBEST CONFIGURATION")

    print_result(best)

    print("\nKnown accepted:", best["known_accepted"])
    print("Known correct:", best["known_correct"])
    print("Known wrong:", best["known_wrong"])

    print("Unknown accepted:", best["unknown_accepted"])
    print("Unknown rejected:", best["unknown_rejected"])

    output = {
        **best,
        "model": "camera_words_v3.pt",
        "known_split": "validation",
        "known_samples": len(known_cam),
        "unknown_samples": len(unknown_cam),
        "all_targets_met": True
    }

    with open(
        REPORTS / "joint_calibration.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(output, f, indent=4)

    print("\nJoint calibration saved successfully.")

else:

    print("\nNo configuration met all three targets.")

    alternatives = [
        r for r in results
        if r["known_accuracy"] >= MIN_ACCURACY
        and r["known_coverage"] >= MIN_COVERAGE
    ]

    alternatives.sort(
        key=lambda r: (
            r["unknown_rejection"],
            r["known_coverage"],
            r["known_accuracy"]
        ),
        reverse=True
    )

    print("\nBEST ALTERNATIVES")

    for r in alternatives[:10]:
        print_result(r)

    print("\nExisting calibration remains unchanged.")

print("\nOptimization completed.")
print("Results saved to:", csv_path)
