import argparse
import hashlib
import json
import re
import sqlite3
from pathlib import Path

import cv2
import numpy as np

from config import SEQ_LEN, GLOVE_DIM, CAM_DIM
from features import resample_with_gaps
from camera import HandTracker


DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

DATASET_PATH = DATA_DIR / "include_dataset.npz"
CLASSES_PATH = DATA_DIR / "include_classes.json"
CACHE_PATH = DATA_DIR / "include_progress.sqlite"

VIDEO_EXT = {
    ".mp4", ".avi", ".mov",
    ".mkv", ".webm", ".mpeg", ".mpg"
}

parser = argparse.ArgumentParser()
parser.add_argument("root")
args = parser.parse_args()

root = Path(args.root).resolve()

if not root.is_dir():
    raise SystemExit(f"Folder not found: {root}")


# Normalize class names
def normalize_label(name):

    name = re.sub(r"^\d+\.\s*", "", name)
    name = name.strip().lower()
    name = re.sub(r"[^a-z0-9]+", "_", name)

    return name.strip("_")


# Generate exact video fingerprint
def file_hash(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        while True:

            chunk = f.read(1024 * 1024)

            if not chunk:
                break

            h.update(chunk)

    return h.hexdigest()


# Improve brightness
def enhance_frame(frame):

    lab = cv2.cvtColor(
        frame, cv2.COLOR_BGR2LAB
    )

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    l = clahe.apply(l)

    return cv2.cvtColor(
        cv2.merge((l, a, b)),
        cv2.COLOR_LAB2BGR
    )


# Resize large video frames
def resize_frame(frame):

    h, w = frame.shape[:2]

    scale = min(1.0, 960 / max(h, w))

    if scale < 1:

        frame = cv2.resize(
            frame,
            (int(w * scale), int(h * scale))
        )

    return frame


# Persistent progress database
db = sqlite3.connect(CACHE_PATH)

db.execute("""
CREATE TABLE IF NOT EXISTS samples (
    source TEXT PRIMARY KEY,
    label TEXT,
    sha256 TEXT,
    status TEXT,
    quality REAL,
    features BLOB
)
""")

db.commit()


# Find all videos
videos = []

for path in sorted(root.rglob("*")):

    if path.suffix.lower() not in VIDEO_EXT:
        continue

    if not path.is_file():
        continue

    # Only accept numbered class folders
    if not re.match(r"^\d+\.\s*", path.parent.name):
        continue

    label = normalize_label(path.parent.name)

    if label:
        videos.append((path, label))


print("Total videos:", len(videos))

print(
    "Total classes:",
    len(set(label for _, label in videos))
)

if not videos:
    raise SystemExit("No videos found.")


static_tracker = HandTracker(static=True)


# Extract video landmarks
def process_video(path, keep=90):

    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        cap.release()
        return None, 0.0, "unreadable"

    total = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if total < 5:
        cap.release()
        return None, 0.0, "short_video"

    indices = set(
        np.linspace(
            0,
            total - 1,
            min(keep, total),
            dtype=int
        ).tolist()
    )

    feats = []
    present = []

    tracker = HandTracker(static=False)

    try:

        frame_idx = 0

        while True:

            ok = cap.grab()

            if not ok:
                break

            if frame_idx in indices:

                ok, frame = cap.retrieve()

                feat = None

                if ok:

                    frame = resize_frame(frame)

                    feat, _ = tracker.process(frame)

                    if feat is None:

                        enhanced = enhance_frame(frame)

                        feat, _ = static_tracker.process(
                            enhanced
                        )

                if feat is None:

                    feats.append(
                        np.zeros(
                            CAM_DIM,
                            dtype=np.float32
                        )
                    )

                    present.append(False)

                else:

                    feats.append(feat)
                    present.append(True)

            frame_idx += 1

    finally:

        cap.release()
        tracker.close()

    if not present:
        return None, 0.0, "no_frames"

    quality = float(np.mean(present))

    if quality < 0.50 or sum(present) < 5:

        return None, quality, "low_quality"

    seq = resample_with_gaps(
        np.asarray(feats),
        np.asarray(present),
        SEQ_LEN
    )

    seq = np.asarray(seq, dtype=np.float32)

    if seq.shape != (SEQ_LEN, CAM_DIM):

        return None, quality, "invalid_shape"

    if not np.isfinite(seq).all():

        return None, quality, "invalid_values"

    return seq, quality, "success"


# Process videos with resume support
try:

    for i, (path, label) in enumerate(videos, 1):

        source = path.relative_to(root).as_posix()

        existing = db.execute(
            "SELECT status FROM samples WHERE source=?",
            (source,)
        ).fetchone()

        if existing:

            print(
                f"[{i}/{len(videos)}] "
                f"{label}: already processed"
            )

            continue

        sha = file_hash(path)

        duplicate = db.execute(
            """
            SELECT source FROM samples
            WHERE sha256=? AND status='success'
            """,
            (sha,)
        ).fetchone()

        if duplicate:

            seq = None
            quality = 0.0
            status = "duplicate"

        else:

            seq, quality, status = process_video(path)

        blob = (
            seq.tobytes()
            if seq is not None
            else None
        )

        db.execute(
            """
            INSERT INTO samples
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                source,
                label,
                sha,
                status,
                quality,
                blob
            )
        )

        db.commit()

        print(
            f"[{i}/{len(videos)}] "
            f"{label}: {status} | "
            f"Detection: {quality:.1%}",
            flush=True
        )

except KeyboardInterrupt:

    print("\nProcessing paused.")
    print("Progress saved. Rerun to resume.")

finally:

    static_tracker.close()


# Export successfully processed samples
rows = db.execute("""
SELECT source, label, sha256, quality, features
FROM samples
WHERE status='success'
ORDER BY label, source
""").fetchall()

if not rows:

    db.close()

    raise SystemExit("No usable samples yet.")


classes = sorted(set(row[1] for row in rows))

class_map = {
    label: i
    for i, label in enumerate(classes)
}

C = []
Y = []
sources = []
hashes = []
qualities = []

for source, label, sha, quality, blob in rows:

    seq = np.frombuffer(
        blob,
        dtype=np.float32
    ).reshape(SEQ_LEN, CAM_DIM)

    C.append(seq)
    Y.append(class_map[label])
    sources.append(source)
    hashes.append(sha)
    qualities.append(quality)


np.savez_compressed(

    DATASET_PATH,

    cam=np.stack(C),

    glove=np.zeros(
        (len(Y), SEQ_LEN, GLOVE_DIM),
        dtype=np.float32
    ),

    y=np.array(Y, dtype=np.int64),

    signer=np.full(
        len(Y), -1, dtype=np.int64
    ),

    source=np.array(sources),

    sha256=np.array(hashes),

    quality=np.array(
        qualities, dtype=np.float32
    )
)

with open(CLASSES_PATH, "w") as f:

    json.dump(classes, f, indent=4)


print("\n========== INCLUDE RESULTS ==========")

for status, count in db.execute("""
SELECT status, COUNT(*)
FROM samples
GROUP BY status
"""):

    print(status, ":", count)

print("\nUsable samples:", len(Y))
print("Usable classes:", len(classes))

counts = np.bincount(
    Y, minlength=len(classes)
)

print("\nSamples per class:")

for label, count in zip(classes, counts):

    print(label, ":", count)

print("\nSaved:", DATASET_PATH)
print("Saved:", CLASSES_PATH)

print("NOTE: Real signer IDs are unknown.")

db.close()