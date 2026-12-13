
import json
import numpy as np
import torch

from pathlib import Path
from collections import Counter
from models import SignNet
from config import SEQ_LEN, GLOVE_DIM

BASE = Path(__file__).resolve().parent

THRESHOLD = 0.95

# Load alphabet classes

with open(BASE / "data/classes.json") as f:
    classes = json.load(f)

# Load model

ck = torch.load(
    BASE / "models/camera.pt",
    map_location="cpu",
    weights_only=False
)

model = SignNet(
    mode="camera",
    n_classes=len(classes)
)

model.load_state_dict(ck["state"])
model.eval()

# Load fresh unknown samples

with np.load(
    BASE / "data/unknown_test_samples.npz"
) as data:
    C = data["cam"].astype(np.float32)

# Normalize

cm = np.asarray(ck["cm"], dtype=np.float32)
cs = np.asarray(ck["cs"], dtype=np.float32)

mask = np.any(C != 0, axis=-1, keepdims=True)

C = np.where(
    mask,
    (C - cm) / np.maximum(cs, 1e-6),
    0
).astype(np.float32)

G = np.zeros(
    (len(C), SEQ_LEN, GLOVE_DIM),
    dtype=np.float32
)

# Predict

with torch.inference_mode():

    logits = model(
        torch.tensor(G),
        torch.tensor(C)
    )

    probabilities = torch.softmax(logits, dim=1)

    confidence, predictions = probabilities.max(dim=1)

confidence = confidence.numpy()
predictions = predictions.numpy()

# Apply fixed threshold

accepted = confidence >= THRESHOLD

total = len(C)
accepted_count = int(accepted.sum())
rejected_count = total - accepted_count

rejection_rate = rejected_count / total

print("\n" + "=" * 50)
print("INDEPENDENT ALPHABET UNKNOWN TEST")
print("=" * 50)

print("Total samples:", total)
print("Confidence threshold:", THRESHOLD)
print("Accepted:", accepted_count)
print("Rejected:", rejected_count)

print(f"Rejection rate: {rejection_rate:.2%}")

print(
    f"False acceptance rate: "
    f"{accepted_count / total:.2%}"
)

print(
    f"Average confidence: "
    f"{confidence.mean():.2%}"
)

print(
    f"Maximum confidence: "
    f"{confidence.max():.2%}"
)

print("\nFALSE PREDICTIONS")

errors = Counter(
    classes[predictions[i]].upper()
    for i in range(total)
    if accepted[i]
)

if errors:
    for label, count in errors.most_common():
        print(f"{label}: {count}")
else:
    print("None")

# Save results

result = {
    "model": "camera.pt",
    "threshold": THRESHOLD,
    "total_samples": total,
    "accepted": accepted_count,
    "rejected": rejected_count,
    "rejection_rate": rejection_rate,
    "false_acceptance_rate": accepted_count / total,
    "average_confidence": float(confidence.mean()),
    "false_predictions": dict(errors)
}

output = (
    BASE / "evaluation"
    / "alphabet_unknown_test_results.json"
)

output.parent.mkdir(exist_ok=True)

with open(output, "w") as f:
    json.dump(result, f, indent=4)

print("\nResults saved to:", output)
print("Evaluation completed.")
