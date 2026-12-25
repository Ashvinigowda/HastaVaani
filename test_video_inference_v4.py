
import cv2
import numpy as np
import time

from pathlib import Path
from inference_v4 import InferenceV4
from tracker_v4_improved import TrackerV4Improved
from features_v4 import FeatureExtractorV4

ROOT = Path(__file__).resolve().parent

ROOTS = {
    "INCLUDE": ROOT.parent / "include_extracted",
    "V2": ROOT.parent / "isl_words"
}

TARGET_FPS = 20
MAX_RESOLUTION = 960
NUM_VIDEOS = 20

engine = InferenceV4()


def resize_frame(frame):

    h, w = frame.shape[:2]

    scale = MAX_RESOLUTION / max(h, w)

    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    interpolation = (
        cv2.INTER_AREA if scale < 1
        else cv2.INTER_LINEAR
    )

    return cv2.resize(
        frame,
        (new_w, new_h),
        interpolation=interpolation
    )


def extract_video(path):

    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {path}")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not np.isfinite(fps) or fps <= 0:
        fps = 25.0

    tracker = TrackerV4Improved(offline=True)
    extractor = FeatureExtractorV4()

    features = []

    frame_index = 0
    last_bucket = -1

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            timestamp = frame_index / fps
            frame_index += 1

            bucket = int(
                timestamp * TARGET_FPS + 1e-6
            )

            if bucket <= last_bucket:
                continue

            last_bucket = bucket

            frame = resize_frame(frame)
            frame = cv2.flip(frame, 1)

            _, hands, face = tracker.process(
                frame,
                now=timestamp,
                draw=False
            )

            feature = extractor.extract(
                hands,
                face,
                now=timestamp
            )

            features.append(feature)

    finally:

        cap.release()
        tracker.close()

    features = np.asarray(
        features, dtype=np.float32
    )

    if len(features) < 5:
        raise ValueError("Too few frames")

    if features.shape[1] != 308:
        raise ValueError("Invalid feature dimension")

    if not np.isfinite(features).all():
        raise ValueError("Invalid feature values")

    return features


dataset = np.load(
    ROOT / "data/words_dataset_v3.npz",
    allow_pickle=True
)

splits = np.load(
    ROOT / "data/words_splits_v3.npz"
)

rng = np.random.default_rng(42)

indices = rng.choice(
    splits["val"],
    size=NUM_VIDEOS,
    replace=False
)

correct = 0
accepted = 0
accepted_correct = 0
processed = 0
failed = 0

latencies = []

total_start = time.perf_counter()

print("\nACTUAL ISL VIDEO TEST")
print("=" * 65)

for count, index in enumerate(indices, 1):

    origin = str(dataset["origin"][index])

    source = str(
        dataset["source"][index]
    ).replace("\\", "/")

    expected = engine.classes[
        int(dataset["y"][index])
    ]

    path = ROOTS[origin] / source

    print(f"\n[{count}/{NUM_VIDEOS}]")
    print("Expected:", expected)

    try:

        features = extract_video(path)

        result = engine.predict(features)

        prediction = result["label"]
        confidence = result["confidence"]

        is_correct = prediction == expected
        is_accepted = result["accepted"]

        processed += 1
        correct += int(is_correct)

        if is_accepted:

            accepted += 1
            accepted_correct += int(is_correct)

        latencies.append(result["latency_ms"])

        hand_rate = np.mean(
            np.any(
                features[:, 305:307] > 0.5,
                axis=1
            )
        ) * 100

        face_rate = np.mean(
            features[:, 307] > 0.5
        ) * 100

        print("Predicted:", prediction)
        print(f"Confidence: {confidence:.2%}")
        print("Frames:", len(features))
        print(f"Hand detection: {hand_rate:.2f}%")
        print(f"Face detection: {face_rate:.2f}%")
        print("Accepted:", is_accepted)
        print("Correct:", is_correct)

        print("Top 3:")

        for item in result["top3"]:

            print(
                f"  {item['label']}: "
                f"{item['confidence']:.2%}"
            )

        print(
            f"Inference: "
            f"{result['latency_ms']:.2f} ms"
        )

    except Exception as error:

        failed += 1
        print("FAILED:", error)


print("\n" + "=" * 65)
print("FINAL RESULTS")
print("=" * 65)

print("Processed:", processed)
print("Failed:", failed)
print("Correct predictions:", correct)

if processed:

    print(
        f"Raw accuracy: "
        f"{correct / processed:.2%}"
    )

    print(
        f"Coverage: "
        f"{accepted / processed:.2%}"
    )

print("Accepted:", accepted)
print("Accepted correct:", accepted_correct)
print("Accepted wrong:", accepted - accepted_correct)

if accepted:

    print(
        f"Accepted accuracy: "
        f"{accepted_correct / accepted:.2%}"
    )

if latencies:

    print(
        f"Median inference: "
        f"{np.median(latencies):.2f} ms"
    )

print(
    f"Total time: "
    f"{time.perf_counter() - total_start:.2f} seconds"
)

print("\nVIDEO TEST COMPLETED")
