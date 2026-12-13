
import json
import csv
import numpy as np
import torch

from pathlib import Path
from models import SignNet

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
REPORTS = BASE / "evaluation"

REPORTS.mkdir(exist_ok=True)

print("Loading validation dataset...")

dataset = np.load(DATA / "words_dataset_v3.npz")
splits = np.load(DATA / "words_splits_v3.npz")

val_idx = splits["val"]

assert not set(val_idx) & set(splits["train"])
assert not set(val_idx) & set(splits["test"])

checkpoint = torch.load(
    BASE / "models" / "camera_words_v3.pt",
    map_location="cpu",
    weights_only=False
)

classes = checkpoint["classes"]

C = dataset["cam"][val_idx].astype(np.float32)
G = dataset["glove"][val_idx].astype(np.float32)
y = dataset["y"][val_idx].astype(int)

cm = np.asarray(checkpoint["cm"], dtype=np.float32)
cs = np.asarray(checkpoint["cs"], dtype=np.float32)

mask = np.any(C != 0, axis=-1, keepdims=True)

C = np.where(
    mask,
    (C - cm) / np.maximum(cs, 1e-6),
    0
).astype(np.float32)

model = SignNet(
    mode="camera",
    n_classes=len(classes)
)

model.load_state_dict(checkpoint["state"])
model.eval()

predictions = []
confidences = []
margins = []

print("Running validation predictions...")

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

        predictions.extend(indices[:, 0].tolist())
        confidences.extend(values[:, 0].tolist())

        margins.extend(
            (values[:, 0] - values[:, 1]).tolist()
        )

predictions = np.array(predictions)
confidences = np.array(confidences)
margins = np.array(margins)

correct = predictions == y

print("\nVALIDATION BASELINE")
print("Samples:", len(y))
print(f"Accuracy: {correct.mean():.2%}")

confidence_thresholds = [
    0.50, 0.55, 0.60, 0.65,
    0.70, 0.75, 0.80, 0.85,
    0.90, 0.95
]

margin_thresholds = [
    0.00, 0.10, 0.15, 0.20,
    0.25, 0.30, 0.40, 0.50
]

results = []

for threshold in confidence_thresholds:

    for margin in margin_thresholds:

        accepted = (
            (confidences >= threshold)
            & (margins >= margin)
        )

        count = int(accepted.sum())

        if count == 0:
            continue

        accuracy = float(correct[accepted].mean())
        coverage = float(accepted.mean())

        results.append({
            "confidence_threshold": threshold,
            "margin_threshold": margin,
            "accuracy": accuracy,
            "coverage": coverage,
            "accepted": count,
            "correct": int(correct[accepted].sum()),
            "wrong": int((~correct[accepted]).sum()),
            "rejected": int((~accepted).sum())
        })

with open(
    REPORTS / "calibration_results.csv",
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(results[0].keys())
    )

    writer.writeheader()
    writer.writerows(results)

# Target: at least 90% accepted accuracy
# while retaining at least 65% of samples.

eligible = [
    r for r in results
    if r["accuracy"] >= 0.90
    and r["coverage"] >= 0.65
]

eligible.sort(
    key=lambda r: (
        r["coverage"],
        r["accuracy"]
    ),
    reverse=True
)

print("\nTOP FILTER COMBINATIONS")

ranked = sorted(
    results,
    key=lambda r: (
        r["accuracy"],
        r["coverage"]
    ),
    reverse=True
)

for r in ranked[:10]:

    print(
        f"Confidence: {r['confidence_threshold']:.2f} | "
        f"Margin: {r['margin_threshold']:.2f} | "
        f"Accuracy: {r['accuracy']:.2%} | "
        f"Coverage: {r['coverage']:.2%}"
    )

if eligible:

    best = eligible[0]

    print("\nRECOMMENDED CONFIGURATION")

    print("Confidence:", best["confidence_threshold"])
    print("Margin:", best["margin_threshold"])
    print(f"Accepted accuracy: {best['accuracy']:.2%}")
    print(f"Coverage: {best['coverage']:.2%}")

    print("Correct:", best["correct"])
    print("Wrong:", best["wrong"])
    print("Rejected:", best["rejected"])

    with open(
        REPORTS / "word_calibration.json",
        "w"
    ) as f:

        json.dump(best, f, indent=4)

else:

    print(
        "\nNo combination met both "
        "accuracy and coverage targets."
    )

print("\nCalibration completed.")
print("Reports saved to:", REPORTS)
