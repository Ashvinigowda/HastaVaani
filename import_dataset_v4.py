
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

OUTPUT = DATA / "v4_samples_final"

TARGET_FPS = 20
FEATURE_DIM = 308
MAX_RESOLUTION = 960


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
    last_bucket = -1

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            timestamp = frame_index / fps
            frame_index += 1

            # Sample approximately 20 FPS
            bucket = int(
                timestamp * TARGET_FPS + 1e-6
            )

            if bucket == last_bucket:
                continue

            last_bucket = bucket

            # Preserve original aspect ratio
            h, w = frame.shape[:2]

            scale = min(
                MAX_RESOLUTION / w,
                MAX_RESOLUTION / h
            )

            frame = cv2.resize(
                frame,
                (
                    max(1, round(w * scale)),
                    max(1, round(h * scale))
                ),
                interpolation=(
                    cv2.INTER_AREA
                    if scale < 1
                    else cv2.INTER_LINEAR
                )
            )

            # Match live camera mirror convention
            frame = cv2.flip(frame, 1)

            # Improved hand and Face ROI tracking
            _, hands, face = tracker.process(
                frame,
                now=timestamp,
                draw=False
            )

            # Extract advanced 308 features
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
        sequence,
        dtype=np.float32
    )

    timestamps = np.asarray(
        timestamps,
        dtype=np.float32
    )

    # Validate extracted features
    if sequence.ndim != 2:
        return None

    if sequence.shape[1] != FEATURE_DIM:
        return None

    if not np.isfinite(sequence).all():
        return None

    if not np.isfinite(timestamps).all():
        return None

    if not np.all(np.diff(timestamps) > 0):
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

        groups.setdefault(
            label, []
        ).append(int(idx))

    classes = list(groups)
    rng.shuffle(classes)

    selected = []

    # Preserve original pilot selection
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
        "--limit",
        type=int,
        default=24,
        help="Number of pilot training samples"
    )

    parser.add_argument(
        "--all",
        action="store_true",
        help="Extract all train, validation and test samples"
    )

    args = parser.parse_args()

    if args.limit <= 0:
        parser.error("--limit must be positive")

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load trusted local V3 dataset
    with np.load(
        DATA / "words_dataset_v3.npz",
        allow_pickle=True
    ) as dataset:

        labels = dataset["y"]
        sources = dataset["source"]
        origins = dataset["origin"]

    # Preserve original dataset partitions
    with np.load(
        DATA / "words_splits_v3.npz"
    ) as splits:

        train_indices = splits["train"]
        val_indices = splits["val"]
        test_indices = splits["test"]

    with open(
        DATA / "words_classes_v3.json",
        encoding="utf-8"
    ) as f:

        classes = json.load(f)

    # Verify that dataset partitions do not overlap
    train_set = set(train_indices.tolist())
    val_set = set(val_indices.tolist())
    test_set = set(test_indices.tolist())

    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)

    split_map = {}

    for idx in train_indices:
        split_map[int(idx)] = "train"

    for idx in val_indices:
        split_map[int(idx)] = "val"

    for idx in test_indices:
        split_map[int(idx)] = "test"

    # Select extraction mode
    if args.all:

        selected = np.concatenate([
            train_indices,
            val_indices,
            test_indices
        ]).tolist()

        mode = "FULL DATASET"

    else:

        selected = select_pilot(
            train_indices,
            labels,
            args.limit
        )

        mode = "PILOT"

    print("\n" + "=" * 60)
    print("HASTAVAANI V4 FINAL DATASET IMPORTER")
    print("=" * 60)

    print("Mode:", mode)
    print("Selected samples:", len(selected))
    print("Feature dimension:", FEATURE_DIM)
    print("Target FPS:", TARGET_FPS)
    print("Maximum resolution:", MAX_RESOLUTION)
    print("Output:", OUTPUT)

    print("\nOriginal dataset splits:")

    print("Training:", len(train_indices))
    print("Validation:", len(val_indices))
    print("Testing:", len(test_indices))

    success_count = 0
    skipped_count = 0
    failed_count = 0

    failed_samples = []

    start = time.perf_counter()

    try:

        for position, idx in enumerate(selected, 1):

            idx = int(idx)

            label_id = int(labels[idx])
            label = classes[label_id]

            origin = str(origins[idx])
            source = str(sources[idx])

            split = split_map[idx]

            output_file = (
                OUTPUT / f"{idx:05d}.npz"
            )

            # Resume previously completed samples
            if output_file.exists():

                try:

                    with np.load(
                        output_file,
                        allow_pickle=False
                    ) as saved:

                        x = saved["features"]
                        t = saved["timestamps"]

                        valid = (
                            x.ndim == 2
                            and x.shape[1] == FEATURE_DIM
                            and len(x) >= 5
                            and len(x) == len(t)
                            and np.isfinite(x).all()
                            and np.isfinite(t).all()
                            and np.all(np.diff(t) > 0)
                            and int(saved["sample_index"].item()) == idx
                            and str(saved["split"].item()) == split
                        )

                    if valid:

                        skipped_count += 1

                        print(
                            f"[{position}/{len(selected)}] "
                            f"{label} | Already saved"
                        )

                        continue

                except Exception:
                    pass

                print("Invalid saved sample. Reprocessing.")

            root = ROOTS.get(origin)

            if root is None:

                print("Unknown origin:", origin)

                failed_count += 1
                failed_samples.append({
                    "index": idx,
                    "reason": "Unknown origin"
                })

                continue

            path = root / Path(source)

            if not path.exists():

                print("Missing video:", path)

                failed_count += 1
                failed_samples.append({
                    "index": idx,
                    "reason": "Missing video",
                    "source": source
                })

                continue

            print(
                f"\n[{position}/{len(selected)}] "
                f"{label} | {origin} | {split}"
            )

            sample_start = time.perf_counter()

            try:

                result = extract_video(path)

                if result is None:

                    print("Extraction failed")

                    failed_count += 1
                    failed_samples.append({
                        "index": idx,
                        "reason": "Extraction failed"
                    })

                    continue

                sequence, timestamps, quality = result

                # Atomic save prevents incomplete files
                temporary = (
                    OUTPUT / f"{idx:05d}.tmp.npz"
                )

                np.savez_compressed(
                    temporary,

                    features=sequence,
                    timestamps=timestamps,

                    y=label_id,
                    label=label,

                    source=source,
                    origin=origin,

                    sample_index=idx,
                    split=split,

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
                    "Two-hand detection:",
                    f"{quality['two_hand_detection']:.1%}"
                )

                print(
                    "Duration:",
                    f"{quality['duration']:.2f}s"
                )

                sample_elapsed = (
                    time.perf_counter() - sample_start
                )

                print(
                    "Processing time:",
                    f"{sample_elapsed:.2f}s"
                )

                elapsed = (
                    time.perf_counter() - start
                )

                remaining = len(selected) - position

                if success_count > 0:

                    eta = (
                        elapsed / success_count
                    ) * remaining

                    print(
                        "Approximate remaining time:",
                        f"{eta / 60:.1f} minutes"
                    )

            except Exception as error:

                print("Error:", error)

                failed_count += 1

                failed_samples.append({
                    "index": idx,
                    "reason": str(error)
                })

    except KeyboardInterrupt:

        print("\nExtraction paused.")
        print("Completed samples have been saved.")
        print("Run the same command to resume.")

    finally:

        elapsed = time.perf_counter() - start

        print("\n" + "=" * 60)
        print("V4 FINAL EXTRACTION SUMMARY")
        print("=" * 60)

        print("Mode:", mode)
        print("Successful:", success_count)
        print("Already saved:", skipped_count)
        print("Failed:", failed_count)

        print(
            "Total completed:",
            success_count + skipped_count
        )

        print(
            "Time:",
            round(elapsed, 2),
            "seconds"
        )

        print(
            "Time in minutes:",
            round(elapsed / 60, 2)
        )

        if failed_samples:

            failure_file = (
                DATA / "v4_failed_samples.json"
            )

            with open(
                failure_file,
                "w",
                encoding="utf-8"
            ) as f:

                json.dump(
                    failed_samples,
                    f,
                    indent=4
                )

            print(
                "Failure report:",
                failure_file
            )


if __name__ == "__main__":
    main()
