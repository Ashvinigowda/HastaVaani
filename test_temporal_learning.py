
import numpy as np
import torch
import pandas as pd

from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score
from models import SignNet
from features import resample_with_gaps
from config import SEQ_LEN, GLOVE_DIM

torch.set_num_threads(2)

MODEL_PATH = "models/camera_words_v3.pt"
DATA_PATH = "data/words_dataset_v3.npz"
SPLIT_PATH = "data/words_splits_v3.npz"

# Load dataset
data = np.load(DATA_PATH, allow_pickle=True)
splits = np.load(SPLIT_PATH)

test_indices = splits["test"]

X = data["cam"][test_indices].astype(np.float32)
y = data["y"][test_indices]

# Load existing model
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

rng = np.random.default_rng(42)

print("Model loaded")
print("Classes:", len(classes))
print("Test samples:", len(X))
print("Input shape:", X.shape)


def normalize(x):

    mask = np.any(
        x != 0,
        axis=-1,
        keepdims=True
    )

    return np.where(
        mask,
        (x - cm) / np.maximum(cs, 1e-6),
        0
    ).astype(np.float32)


def evaluate(samples):

    predictions = []
    confidences = []

    with torch.inference_mode():

        for start in range(0, len(samples), 32):

            batch = samples[start:start + 32]

            cam = torch.from_numpy(
                normalize(batch)
            )

            glove = torch.zeros(
                (len(batch), SEQ_LEN, GLOVE_DIM),
                dtype=torch.float32
            )

            logits = model(glove, cam)

            probs = torch.softmax(
                logits, dim=1
            )

            conf, pred = probs.max(dim=1)

            predictions.extend(pred.numpy())
            confidences.extend(conf.numpy())

    return (
        np.asarray(predictions),
        np.asarray(confidences)
    )


# Experiment 1: Original movement
original = X.copy()

# Experiment 2: Reverse movement
reversed_seq = X[:, ::-1, :].copy()

# Experiment 3: Shuffle temporal order
shuffled = np.stack([
    sample[rng.permutation(len(sample))]
    for sample in X
])

# Experiment 4: Remove movement
static = []

for sample in X:

    valid = np.flatnonzero(
        np.any(sample != 0, axis=1)
    )

    if len(valid):

        middle = valid[len(valid) // 2]

        frame = sample[middle]

    else:

        frame = sample[len(sample) // 2]

    static.append(
        np.repeat(
            frame[None, :],
            SEQ_LEN,
            axis=0
        )
    )

static = np.asarray(
    static, dtype=np.float32
)

# Experiment 5: Incomplete movement
half = []

for sample in X:

    first_half = sample[:SEQ_LEN // 2]

    present = np.any(
        first_half != 0,
        axis=1
    )

    half.append(
        resample_with_gaps(
            first_half,
            present,
            SEQ_LEN
        )
    )

half = np.asarray(
    half, dtype=np.float32
)

experiments = {
    "Original": original,
    "Reversed": reversed_seq,
    "Shuffled": shuffled,
    "Static": static,
    "Half gesture": half
}

results = []
details = pd.DataFrame({
    "Sample": test_indices,
    "Actual": [classes[int(i)] for i in y]
})

original_predictions = None

for name, samples in experiments.items():

    print("\nEvaluating:", name)

    pred, conf = evaluate(samples)

    accuracy = accuracy_score(y, pred)

    f1 = f1_score(
        y,
        pred,
        average="macro",
        zero_division=0
    )

    accepted = conf >= 0.80

    coverage = accepted.mean()

    accepted_accuracy = (
        accuracy_score(
            y[accepted],
            pred[accepted]
        )
        if accepted.any()
        else np.nan
    )

    if original_predictions is None:
        original_predictions = pred.copy()

    agreement = np.mean(
        pred == original_predictions
    )

    results.append({
        "Experiment": name,
        "Accuracy (%)": accuracy * 100,
        "Macro F1": f1,
        "Average confidence (%)": conf.mean() * 100,
        "Coverage (%)": coverage * 100,
        "Accepted accuracy (%)": accepted_accuracy * 100,
        "Original agreement (%)": agreement * 100
    })

    details[name + " prediction"] = [
        classes[int(i)] for i in pred
    ]

    details[name + " confidence"] = conf

    print(f"Accuracy: {accuracy:.2%}")
    print(f"Macro F1: {f1:.4f}")
    print(f"Average confidence: {conf.mean():.2%}")
    print(f"Coverage: {coverage:.2%}")
    print(f"Accepted accuracy: {accepted_accuracy:.2%}")
    print(f"Original agreement: {agreement:.2%}")


report = pd.DataFrame(results)

baseline = report.loc[
    report["Experiment"] == "Original",
    "Accuracy (%)"
].iloc[0]

report["Accuracy drop (pp)"] = (
    baseline - report["Accuracy (%)"]
)

Path("evaluation").mkdir(exist_ok=True)

report.to_csv(
    "evaluation/temporal_learning_results.csv",
    index=False
)

details.to_csv(
    "evaluation/temporal_sample_predictions.csv",
    index=False
)

print("\n" + "=" * 60)
print("TEMPORAL LEARNING RESULTS")
print("=" * 60)

print(report.round(2).to_string(index=False))

print("\nResults saved successfully.")
