
import json
import csv
import numpy as np
import torch

from pathlib import Path
from collections import Counter

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from models import SignNet
from config import SEQ_LEN, GLOVE_DIM

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
REPORTS = BASE / "evaluation"

REPORTS.mkdir(exist_ok=True)

# ============== LOAD DATASET ==============

print("Loading alphabet dataset...")

with np.load(DATA / "dataset.npz") as dataset:

    C = dataset["cam"].astype(np.float32)
    G = dataset["glove"].astype(np.float32)
    Y = dataset["y"].astype(int)
    S = dataset["signer"]

with open(DATA / "classes.json") as f:
    classes = json.load(f)

# Reconstruct original default split

groups = np.unique(S)

test_ids = groups[-3:]

test_mask = np.isin(S, test_ids)
train_mask = ~test_mask

print("Total samples:", len(Y))
print("Total classes:", len(classes))
print("Training groups:", groups[:-3])
print("Testing groups:", test_ids)
print("Training samples:", train_mask.sum())
print("Testing samples:", test_mask.sum())

C = C[test_mask]
G = G[test_mask]
Y = Y[test_mask]

# ============== LOAD MODEL ==============

checkpoint = torch.load(
    BASE / "models" / "camera.pt",
    map_location="cpu",
    weights_only=False
)

if "classes" in checkpoint:
    assert list(checkpoint["classes"]) == classes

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

        for start in range(0, len(C), 64):

            end = start + 64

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

            if start % 640 == 0:
                print(
                    f"Processed "
                    f"{min(end, len(C))}/{len(C)}"
                )

    return (
        np.array(predictions),
        np.array(confidences),
        np.array(margins)
    )


# ============== ALPHABET EVALUATION ==============

print("\nEvaluating alphabet model...")

pred, conf, margins = predict(C)

correct = pred == Y

accuracy = accuracy_score(Y, pred)

macro_f1 = f1_score(
    Y,
    pred,
    labels=list(range(len(classes))),
    average="macro",
    zero_division=0
)

print("\n" + "=" * 55)
print("ALPHABET MODEL TEST RESULTS")
print("=" * 55)

print("Total samples:", len(Y))
print("Correct:", int(correct.sum()))
print("Incorrect:", int((~correct).sum()))

print(f"Accuracy: {accuracy:.2%}")
print(f"Macro F1: {macro_f1:.4f}")
print(f"Average confidence: {conf.mean():.2%}")

# ============== CLASSIFICATION REPORT ==============

report = classification_report(
    Y,
    pred,
    labels=list(range(len(classes))),
    target_names=classes,
    zero_division=0
)

print("\nCLASSIFICATION REPORT")
print(report)

with open(
    REPORTS / "alphabet_classification_report.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write(report)

# ============== CONFUSION MATRIX ==============

matrix = confusion_matrix(
    Y,
    pred,
    labels=list(range(len(classes)))
)

with open(
    REPORTS / "alphabet_confusion_matrix.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)
    writer.writerow(["Actual / Predicted"] + classes)

    for label, row in zip(classes, matrix):
        writer.writerow([label] + row.tolist())

# ============== UNKNOWN GESTURES ==============

print("\nEvaluating unknown gestures...")

with np.load(
    DATA / "unknown_samples.npz"
) as unknown_data:

    unknown_cam = unknown_data["cam"].astype(np.float32)

unknown_pred, unknown_conf, unknown_margin = predict(
    unknown_cam
)

# ============== THRESHOLD ANALYSIS ==============

print("\nCONFIDENCE THRESHOLD ANALYSIS")

thresholds = [
    0.50, 0.60, 0.70, 0.75,
    0.80, 0.85, 0.90, 0.95
]

results = []

for threshold in thresholds:

    accepted = conf >= threshold
    count = int(accepted.sum())

    accepted_accuracy = (
        float(correct[accepted].mean())
        if count else 0
    )

    coverage = float(accepted.mean())

    unknown_rejection = float(
        (unknown_conf < threshold).mean()
    )

    print(
        f"Threshold: {threshold:.2f} | "
        f"Accuracy: {accepted_accuracy:.2%} | "
        f"Coverage: {coverage:.2%} | "
        f"Unknown rejection: {unknown_rejection:.2%}"
    )

    results.append({
        "threshold": threshold,
        "accepted_accuracy": accepted_accuracy,
        "coverage": coverage,
        "unknown_rejection": unknown_rejection,
        "accepted": count
    })

# ============== MOST COMMON ERRORS ==============

print("\nMOST FREQUENT CLASSIFICATION ERRORS")

errors = Counter(
    (classes[a], classes[b])
    for a, b in zip(Y, pred)
    if a != b
)

if errors:

    for (actual, predicted), count in errors.most_common(15):

        print(
            f"{actual.upper()} -> "
            f"{predicted.upper()}: {count}"
        )

else:
    print("No classification errors")

# ============== SAVE RESULTS ==============

summary = {
    "model": "camera.pt",
    "split": "reconstructed_default",
    "test_groups": test_ids.tolist(),
    "classes": len(classes),
    "test_samples": len(Y),
    "accuracy": float(accuracy),
    "macro_f1": float(macro_f1),
    "average_confidence": float(conf.mean()),
    "unknown_samples": len(unknown_cam),
    "threshold_results": results
}

with open(
    REPORTS / "alphabet_test_results.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(summary, f, indent=4)

with open(
    REPORTS / "alphabet_predictions.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "Actual",
        "Predicted",
        "Confidence",
        "Margin",
        "Correct"
    ])

    for i in range(len(Y)):

        writer.writerow([
            classes[Y[i]],
            classes[pred[i]],
            float(conf[i]),
            float(margins[i]),
            bool(correct[i])
        ])

print("\nEvaluation completed.")
print("Reports saved to:", REPORTS)
