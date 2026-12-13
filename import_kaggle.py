import argparse
import json
import os
import random
import cv2
import numpy as np

from config import SEQ_LEN, GLOVE_DIM, CAM_DIM
from features import resample_with_gaps
from camera import HandTracker

DATASET_PATH = "data/words_dataset_v2.npz"
CLASSES_FILE = "data/words_classes_v2.json"

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VID_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpg", ".mpeg"}

ap = argparse.ArgumentParser()

ap.add_argument("root")
ap.add_argument("--max-per-class", type=int, default=200)
ap.add_argument("--class-from", default="parent",
                choices=["parent", "top"])
ap.add_argument("--signers", type=int, default=5)
ap.add_argument("--seed", type=int, default=0)

a = ap.parse_args()

random.seed(a.seed)
root = os.path.abspath(a.root)

if not os.path.isdir(root):
    raise SystemExit(f"Folder not found: {root}")

# Find dataset files
by_class = {}

for dp, _, files in os.walk(root):
    for fn in sorted(files):

        ext = os.path.splitext(fn)[1].lower()

        if ext not in IMG_EXT and ext not in VID_EXT:
            continue

        rel = os.path.relpath(dp, root)

        if rel == ".":
            continue

        cls = (
            rel.split(os.sep)[0]
            if a.class_from == "top"
            else os.path.basename(dp)
        )

        cls = cls.strip().lower().replace(" ", "_")

        by_class.setdefault(cls, []).append(
            os.path.join(dp, fn)
        )

classes = sorted(by_class)

if len(classes) < 2:
    raise SystemExit("Not enough class folders found.")

print("Total classes:", len(classes))
print("Total files:", sum(len(v) for v in by_class.values()))

img_tracker = HandTracker(static=True)

# Improve frame brightness and contrast
def enhance_frame(frame):

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    l = clahe.apply(l)

    lab = cv2.merge((l, a, b))

    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def from_image(path):

    img = cv2.imread(path)

    if img is None:
        return None

    feat, _ = img_tracker.process(img)

    if feat is None:
        feat, _ = img_tracker.process(enhance_frame(img))

    if feat is None:
        return None

    return np.repeat(feat[None], SEQ_LEN, axis=0)


def from_video(path, keep=90):

    cap = cv2.VideoCapture(path)
    frames = []

    while True:

        ok, frame = cap.read()

        if not ok:
            break

        frames.append(frame)

    cap.release()

    if len(frames) < 5:
        return None, "unreadable_or_short"

    indices = np.linspace(
        0,
        len(frames) - 1,
        min(keep, len(frames)),
        dtype=int
    )

    feats = []
    present = []

    # Reset tracking for every video
    tracker = HandTracker(static=False)

    try:
        for idx in indices:

            frame = frames[idx]

            feat, _ = tracker.process(frame)

            # Retry failed detection with enhanced image
            if feat is None:

                enhanced = enhance_frame(frame)

                feat, _ = img_tracker.process(enhanced)

            if feat is None:

                feats.append(
                    np.zeros(CAM_DIM, dtype=np.float32)
                )

                present.append(False)

            else:

                feats.append(feat)
                present.append(True)

    finally:
        tracker.close()

    detection_rate = np.mean(present)

    # Accept videos with at least 35% detected frames
    if detection_rate < 0.35 or sum(present) < 5:
        return None, "insufficient_landmarks"

    seq = resample_with_gaps(
        np.array(feats),
        np.array(present),
        SEQ_LEN
    )

    return seq, "success"


C, Y, S = [], [], []
sources = []

used = 0
skipped = 0

failures = {
    "unreadable_or_short": 0,
    "insufficient_landmarks": 0,
    "image_failed": 0
}

# Process every class
for ci, cls in enumerate(classes):

    files = sorted(by_class[cls])
    random.shuffle(files)

    ok_count = 0

    for file_idx, path in enumerate(files):

        if ok_count >= a.max_per_class:
            break

        ext = os.path.splitext(path)[1].lower()

        if ext in IMG_EXT:

            seq = from_image(path)
            reason = "image_failed"

        else:

            seq, reason = from_video(path)

        if seq is None:

            skipped += 1
            failures[reason] += 1
            continue

        C.append(seq)
        Y.append(ci)
        S.append(file_idx % a.signers)
        sources.append(os.path.relpath(path, root))

        ok_count += 1
        used += 1

    print(
        f"[{ci + 1}/{len(classes)}] "
        f"{cls}: {ok_count}/{len(files)} samples"
    )

img_tracker.close()

if used == 0:
    raise SystemExit("No usable samples found.")

# Remove empty classes
counts = np.bincount(
    np.array(Y),
    minlength=len(classes)
)

keep = [
    i for i in range(len(classes))
    if counts[i] > 0
]

dropped = [
    classes[i]
    for i in range(len(classes))
    if counts[i] == 0
]

remap = {
    old: new
    for new, old in enumerate(keep)
}

Y = [remap[y] for y in Y]
classes = [classes[i] for i in keep]

# Save improved dataset
os.makedirs("data", exist_ok=True)

np.savez_compressed(
    DATASET_PATH,

    glove=np.zeros(
        (len(Y), SEQ_LEN, GLOVE_DIM),
        dtype=np.float32
    ),

    cam=np.stack(C).astype(np.float32),

    y=np.array(Y, dtype=np.int64),

    signer=np.array(S, dtype=np.int64),

    source=np.array(sources)
)

with open(CLASSES_FILE, "w") as f:
    json.dump(classes, f, indent=4)

# Final statistics
print("\n========== DATASET RESULTS ==========")

print("Total processed:", used + skipped)
print("Successfully used:", used)
print("Skipped:", skipped)
print("Total usable classes:", len(classes))
print("Dropped classes:", dropped)

print(
    f"Acceptance rate: "
    f"{100 * used / (used + skipped):.2f}%"
)

print("\nRejection reasons:")

for reason, count in failures.items():
    print(reason, ":", count)

print("\nSaved:", DATASET_PATH)
print("Saved:", CLASSES_FILE)

print("\nNOTE: Groups are artificial, not real signer IDs.")