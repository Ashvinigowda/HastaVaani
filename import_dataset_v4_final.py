
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from tracker_v4_improved import TrackerV4Improved
from features_v4 import FeatureExtractorV4


DATA = Path("data")

ROOTS = {
    "INCLUDE": Path("../include_extracted"),
    "V2": Path("../isl_words")
}

OUTPUT = DATA / "v4_samples_v2"

TARGET_FPS = 20
FEATURE_DIM = 308


def extract_video(path):

    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        cap.release()
        return None

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not np.isfinite(fps) or fps <= 0:
        fps = 25.0

    tracker = TrackerV4Improved(offline=True)
    extractor = FeatureExtractorV4()

    sequence = []
    timestamps = []

    frame_index = 0
    next_time = 0.0

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            timestamp = frame_index / fps
            frame_index += 1

            if timestamp + 1e-6 < next_time:
                continue

            next_time = timestamp + 1 / TARGET_FPS

            # Match live camera dimensions
            frame = cv2.resize(
                frame, (640, 480)
            )

            # Match live camera mirror convention
            frame = cv2.flip(frame, 1)

            _, hands, face = tracker.process(frame, now=timestamp, draw=False)

            features = extractor.extract(
                hands,
                face,
                now=timestamp
            )

            sequence.append(features)
            timestamps.append(timestamp)

    finally:

        tracker.close()
        cap.release()

    if len(sequence) < 5:
        return None

    sequence = np.asarray(
        sequence, dtype=np.float32
    )

    timestamps = np.asarray(
        timestamps, dtype=np.float32
    )

    if sequence.shape[1] != FEATURE_DIM:
        return None

    if not np.isfinite(sequence).all():
        return None

    # Final three features are presence masks
    left_present = sequence[:, -3] > 0.5
    right_present = sequence[:, -2] > 0.5
    face_present = sequence[:, -1] > 0.5

    hand_present = left_present | right_present

    quality = {
        "frames": len(sequence),
        "duration": float(
            timestamps[-1] - timestamps[0]
        ),
        "hand_detection": float(
            hand_present.mean()
        ),
        "two_hand_detection": float(
            (left_present & right_present).mean()
        ),
        "face_detection": float(
            face_present.mean()
        )
    }

    return sequence, timestamps, quality


def select_pilot(indices, labels, limit):

    rng = np.random.default_rng(42)

    groups = {}

    for idx in indices:

        label = int(labels[idx])

        groups.setdefault(label, []).append(
            int(idx)
        )

    classes = list(groups)
    rng.shuffle(classes)

    selected = []

    # Select up to two videos per class
    for label in classes:

        candidates = groups[label]

        count = min(
            2,
            len(candidates),
            limit - len(selected)
        )

        if count <= 0:
            break

        chosen = rng.choice(
            candidates,
            size=count,
            replace=False
        )

        selected.extend(chosen.tolist())

    return selected


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit", type=int, default=24
    )

    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    OUTPUT.mkdir(
        parents=True, exist_ok=True
    )

    # Load our trusted local V3 dataset
    dataset = np.load(
        DATA / "words_dataset_v3.npz",
        allow_pickle=True
    )

    splits = np.load(
        DATA / "words_splits_v3.npz"
    )

    labels = dataset["y"]
    sources = dataset["source"]
    origins = dataset["origin"]

    with open(
        DATA / "words_classes_v3.json",
        encoding="utf-8"
    ) as f:

        classes = json.load(f)

    train_indices = splits["train"]

    if args.all:
        selected = np.concatenate([
            splits["train"],
            splits["val"],
            splits["test"]
        ]).tolist()
    else:
        selected = select_pilot(
            train_indices,
            labels,
            args.limit
        )

    print("\nHastaVaani V4 Dataset Importer")
    print("Selected samples:", len(selected))
    print("Feature dimension:", FEATURE_DIM)
    print("Output:", OUTPUT)

    success_count = 0
    skipped_count = 0
    failed_count = 0

    start = time.perf_counter()

    for position, idx in enumerate(selected, 1):

        idx = int(idx)

        label_id = int(labels[idx])
        label = classes[label_id]

        origin = str(origins[idx])
        source = str(sources[idx])

        output_file = OUTPUT / f"{idx:05d}.npz"

        if output_file.exists():

            skipped_count += 1
            print(f"[{position}] Already saved")
            continue

        root = ROOTS.get(origin)

        if root is None:

            print("Unknown origin:", origin)
            failed_count += 1
            continue

        path = root / Path(source)

        if not path.exists():

            print("Missing video:", path)
            failed_count += 1
            continue

        print(
            f"\n[{position}/{len(selected)}] "
            f"{label} | {origin}"
        )

        try:

            result = extract_video(path)

            if result is None:

                print("Extraction failed")
                failed_count += 1
                continue

            sequence, timestamps, quality = result

            # Atomic save to support resuming
            temporary = OUTPUT / f"{idx:05d}.tmp.npz"

            np.savez_compressed(
                temporary,
                features=sequence,
                timestamps=timestamps,
                y=label_id,
                label=label,
                source=source,
                origin=origin,
                sample_index=idx,
                quality=json.dumps(quality)
            )

            temporary.replace(output_file)

            success_count += 1

            print("Shape:", sequence.shape)

            print(
                "Hand detection:",
                f"{quality['hand_detection']:.1%}"
            )

            print(
                "Face detection:",
                f"{quality['face_detection']:.1%}"
            )

            print(
                "Duration:",
                f"{quality['duration']:.2f}s"
            )

        except Exception as error:

            print("Error:", error)
            failed_count += 1

    elapsed = time.perf_counter() - start

    print("\n" + "=" * 40)
    print("V4 FINAL EXTRACTION SUMMARY")
    print("=" * 40)

    print("Successful:", success_count)
    print("Already saved:", skipped_count)
    print("Failed:", failed_count)
    print("Time:", round(elapsed, 2), "seconds")


if __name__ == "__main__":
    main()



