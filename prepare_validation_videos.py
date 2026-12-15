
import json
import numpy as np
import pandas as pd

from pathlib import Path

ROOT = Path("../include_extracted")

dataset = np.load(
    "data/words_dataset_v3.npz",
    allow_pickle=True
)

splits = np.load(
    "data/words_splits_v3.npz"
)

with open(
    "data/words_classes_v3.json",
    encoding="utf-8"
) as f:
    classes = json.load(f)

val_indices = splits["val"]

rows = []

for idx in val_indices:

    if dataset["origin"][idx] != "INCLUDE":
        continue

    source = str(dataset["source"][idx])

    path = ROOT / source

    if not path.is_file():
        continue

    label = classes[int(dataset["y"][idx])]

    rows.append({
        "Sample": int(idx),
        "Source": source,
        "Actual": label
    })

df = pd.DataFrame(rows)

if df.empty:
    raise SystemExit("No validation videos found.")

assert not set(df["Sample"]) & set(splits["test"])
assert not set(df["Sample"]) & set(splits["train"])

Path("evaluation").mkdir(exist_ok=True)

df.to_csv(
    "evaluation/validation_videos.csv",
    index=False
)

print("=" * 50)
print("VALIDATION DATASET")
print("=" * 50)

print("Total validation samples:", len(val_indices))
print("Available INCLUDE videos:", len(df))
print("Unique classes:", df["Actual"].nunique())

print("Training overlap: 0")
print("Testing overlap: 0")

print("\nFirst 10 validation videos:")
print(df.head(10).to_string(index=False))

print("\nValidation list saved successfully.")
