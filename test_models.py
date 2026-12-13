
import json
import csv
import numpy as np
import torch

from pathlib import Path
from collections import Counter
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)
from models import SignNet

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
MODELS = BASE / "models"
REPORTS = BASE / "evaluation"

REPORTS.mkdir(exist_ok=True)

print("Loading dataset...")

dataset = np.load(DATA / "words_dataset_v3.npz")
splits = np.load(DATA / "words_splits_v3.npz")

with open(DATA / "words_classes_v3.json", "r") as f:
    classes = json.load(f)

checkpoint = torch.load(
    MODELS / "camera_words_v3.pt",
    map_location="cpu",
    weights_only=False
)

assert list(checkpoint["classes"]) == list(classes)

test_idx = splits["test"]

assert not set(test_idx) & set(splits["train"])
assert not set(test_idx) & set(splits["val"])

print("Dataset keys:", dataset.files)
print("Total classes:", len(classes))
print("Test samples:", len(test_idx))

# Corrected dataset key: cam
C = dataset["cam"][test_idx].astype(np.float32)
G = dataset["glove"][test_idx].astype(np.float32)
y = dataset["y"][test_idx].astype(int)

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

print("\nEvaluating word model...")

predictions = []
confidences = []

with torch.inference_mode():

    for start in range(0, len(C), 32):

        end = start + 32

        camera = torch.tensor(C[start:end])
        glove = torch.tensor(G[start:end])

        logits = model(glove, camera)

        probabilities = torch.softmax(logits, dim=1)

        confidence, predicted = probabilities.max(dim=1)

        predictions.extend(predicted.tolist())
        confidences.extend(confidence.tolist())

predictions = np.array(predictions)
confidences = np.array(confidences)

correct = predictions == y

accuracy = accuracy_score(y, predictions)

macro_f1 = f1_score(
    y,
    predictions,
    labels=list(range(len(classes))),
    average="macro",
    zero_division=0
)

print("\n" + "=" * 50)
print("HASTAVAANI - WORD MODEL EVALUATION")
print("=" * 50)

print("Total test samples:", len(y))
print("Correct predictions:", correct.sum())
print("Incorrect predictions:", (~correct).sum())
print(f"Test accuracy: {accuracy:.2%}")
print(f"Macro F1 score: {macro_f1:.4f}")
print(f"Average confidence: {confidences.mean():.2%}")

if correct.any():
    print(
        f"Correct prediction confidence: "
        f"{confidences[correct].mean():.2%}"
    )

if (~correct).any():
    print(
        f"Wrong prediction confidence: "
        f"{confidences[~correct].mean():.2%}"
    )

print("\nCONFIDENCE THRESHOLD ANALYSIS")

for threshold in [
    0.50, 0.60, 0.70, 0.75,
    0.80, 0.85, 0.90, 0.95
]:

    accepted = confidences >= threshold
    coverage = accepted.mean()

    accepted_accuracy = (
        f"{correct[accepted].mean():.2%}"
        if accepted.any() else "N/A"
    )

    print(
        f"Threshold {threshold:.2f} | "
        f"Accepted: {accepted.sum():3d} | "
        f"Coverage: {coverage:.2%} | "
        f"Accuracy: {accepted_accuracy}"
    )

errors = Counter(
    (classes[a], classes[p])
    for a, p in zip(y, predictions)
    if a != p
)

print("\nMOST FREQUENT INCORRECT PREDICTIONS")

for (actual, predicted), count in errors.most_common(15):

    print(
        f"{actual:20s} -> "
        f"{predicted:20s} : {count}"
    )

report = classification_report(
    y,
    predictions,
    labels=list(range(len(classes))),
    target_names=classes,
    zero_division=0
)

with open(
    REPORTS / "word_classification_report.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write(report)

matrix = confusion_matrix(
    y,
    predictions,
    labels=list(range(len(classes)))
)

with open(
    REPORTS / "word_confusion_matrix.csv",
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)
    writer.writerow(["Actual / Predicted"] + classes)

    for label, row in zip(classes, matrix):
        writer.writerow([label] + row.tolist())

with open(
    REPORTS / "word_predictions.csv",
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "Sample Index",
        "Actual",
        "Predicted",
        "Confidence",
        "Correct"
    ])

    for i, a, p, c in zip(
        test_idx, y, predictions, confidences
    ):

        writer.writerow([
            i,
            classes[a],
            classes[p],
            round(float(c) * 100, 2),
            bool(a == p)
        ])

print("\nReports saved to:", REPORTS)
print("Evaluation completed successfully.")