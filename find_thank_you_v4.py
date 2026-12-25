
import json
import numpy as np
from pathlib import Path

with open("deployment_v4/metadata/v4_classes.json") as f:
    classes = json.load(f)

data = np.load(
    "data/words_dataset_v3.npz",
    allow_pickle=True
)

splits = np.load("data/words_splits_v3.npz")

roots = {
    "INCLUDE": Path("../include_extracted"),
    "V2": Path("../isl_words")
}

label = "thank_you"

if label not in classes:
    raise ValueError("Class not found")

class_id = classes.index(label)

print("Class:", label)
print("Class ID:", class_id)

for split in ["train", "val", "test"]:

    indices = [
        i for i in splits[split]
        if data["y"][i] == class_id
    ]

    print(f"\n{split.upper()}: {len(indices)} videos")

    for i in indices[:3]:

        origin = str(data["origin"][i])
        source = str(data["source"][i])

        path = roots[origin] / source.replace("\\", "/")

        print("Video:", path.resolve())
        print("Exists:", path.exists())
