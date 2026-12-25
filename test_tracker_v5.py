
import cv2
import numpy as np
import time

from tracker_v5 import TrackerV5
from features_v41 import FeatureExtractorV41

from benchmark_hand_recovery_v5 import (
    dataset,
    classes,
    SOURCE_ROOTS,
    resize_frame
)

cv2.setNumThreads(1)

EXPECTED_FRAMES = {
    1834: 33,
    29: 67,
    1128: 34,
    1069: 45,
    2179: 51,
    2246: 107
}

SAMPLES = list(EXPECTED_FRAMES)
TARGET_FPS = 20


def test_video(index):

    origin = str(dataset["origin"][index])
    label = classes[int(dataset["y"][index])]
    source = str(dataset["source"][index])

    path = SOURCE_ROOTS[origin] / source
    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        cap.release()
        print("Cannot open:", path)
        return None

    tracker = TrackerV5(offline=True)
    extractor = FeatureExtractorV41()

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not np.isfinite(fps) or fps <= 0:
        fps = 25.0

    frame_index = 0
    last_bucket = -1
    counts = []
    feature_errors = 0

    print("\n" + "=" * 60)
    print("Sample:", index)
    print("Label:", label)
    print("Origin:", origin)

    try:

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            timestamp = frame_index / fps
            frame_index += 1

            bucket = int(timestamp * TARGET_FPS + 1e-6)

            if bucket <= last_bucket:
                continue

            last_bucket = bucket

            frame = resize_frame(
                cv2.flip(frame, 1), 960
            )

            before = tracker.get_stats()["recovered_frames"]

            display, hands, face = tracker.process(
                frame,
                now=timestamp,
                draw=True
            )

            after = tracker.get_stats()["recovered_frames"]

            recovered = after > before

            counts.append(len(hands))

            features = extractor.extract(
                hands,
                face,
                now=timestamp
            )

            if (
                features.shape != (334,)
                or not np.isfinite(features).all()
            ):
                feature_errors += 1

            if recovered:
                status = "ROI RECOVERED"
                color = (0, 165, 255)

            elif len(hands):
                status = "PRIMARY TRACKER"
                color = (0, 255, 0)

            else:
                status = "NO HANDS"
                color = (0, 0, 255)

            cv2.putText(
                display,
                f"{index} | {label}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                display,
                status,
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

            cv2.putText(
                display,
                f"Frame: {len(counts)}/{EXPECTED_FRAMES[index]}",
                (15, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.imshow(
                "HastaVaani V5 - Landmark Recovery",
                display
            )

            # Automatic playback without skipping.
            cv2.waitKey(1)

    finally:
        cap.release()
        tracker.close()

    stats = tracker.get_stats()
    counts = np.asarray(counts)

    total = len(counts)
    expected = EXPECTED_FRAMES[index]

    primary_frames = stats["primary_detected"]
    detected_frames = int((counts > 0).sum())
    two_hand_frames = int((counts >= 2).sum())

    primary_rate = 100 * primary_frames / max(total, 1)
    v5_rate = 100 * detected_frames / max(total, 1)
    two_hand_rate = 100 * two_hand_frames / max(total, 1)

    complete = total == expected

    print("Frames processed:", total)
    print("Expected frames:", expected)
    print("Frame verification:", "PASS" if complete else "FAIL")

    print(f"Primary detection: {primary_rate:.2f}%")
    print(f"V5 hand detection: {v5_rate:.2f}%")
    print(f"V5 two-hand detection: {two_hand_rate:.2f}%")
    print(f"Improvement: {v5_rate - primary_rate:.2f} pp")

    print("Recovery attempts:", stats["recovery_attempts"])
    print("Recovered frames:", stats["recovered_frames"])
    print("Recovered hands:", stats["recovered_hands"])
    print("Feature errors:", feature_errors)
    print("Identity corrections:", stats["identity_corrections"])
    print("Invalid landmarks:", stats["invalid_landmarks"])

    return {
        "label": label,
        "frames": total,
        "complete": complete,
        "primary_rate": primary_rate,
        "v5_rate": v5_rate,
        "primary_frames": primary_frames,
        "detected_frames": detected_frames,
        "two_hand_frames": two_hand_frames,
        "recovery_attempts": stats["recovery_attempts"],
        "recovered_frames": stats["recovered_frames"],
        "recovered_hands": stats["recovered_hands"],
        "feature_errors": feature_errors,
        "identity_corrections": stats["identity_corrections"],
        "invalid_landmarks": stats["invalid_landmarks"]
    }


def main():

    start = time.perf_counter()
    results = []

    print("=" * 65)
    print("HASTAVAANI V5 - IDENTITY REGRESSION TEST")
    print("=" * 65)
    print("Automatic playback enabled.")
    print("No keyboard input required.")

    try:

        for i, index in enumerate(SAMPLES, 1):

            print(f"\nProcessing video {i}/{len(SAMPLES)}")

            result = test_video(index)

            if result is not None:
                results.append(result)

    finally:
        cv2.destroyAllWindows()

    if not results:
        print("No successful tests.")
        return

    print("\n" + "=" * 75)
    print("FINAL V5 IDENTITY REGRESSION RESULTS")
    print("=" * 75)

    print(
        f"{'Sign':12}"
        f"{'Frames':>8}"
        f"{'Primary':>12}"
        f"{'V5':>12}"
        f"{'Identity':>12}"
        f"{'Status':>10}"
    )

    print("-" * 75)

    for r in results:

        status = "PASS" if r["complete"] else "FAIL"

        print(
            f'{r["label"]:12}'
            f'{r["frames"]:8d}'
            f'{r["primary_rate"]:11.2f}%'
            f'{r["v5_rate"]:11.2f}%'
            f'{r["identity_corrections"]:12d}'
            f'{status:>10}'
        )

    total_frames = sum(r["frames"] for r in results)
    expected_total = sum(EXPECTED_FRAMES.values())

    primary_frames = sum(r["primary_frames"] for r in results)
    detected_frames = sum(r["detected_frames"] for r in results)

    complete_videos = sum(r["complete"] for r in results)

    primary_rate = 100 * primary_frames / max(total_frames, 1)
    v5_rate = 100 * detected_frames / max(total_frames, 1)

    print("\nOVERALL STATISTICS")

    print(f"Completed videos: {complete_videos}/{len(SAMPLES)}")
    print("Total processed frames:", total_frames)
    print("Expected total frames:", expected_total)

    print(
        "Average primary detection:",
        round(np.mean([r["primary_rate"] for r in results]), 2),
        "%"
    )

    print(
        "Average V5 detection:",
        round(np.mean([r["v5_rate"] for r in results]), 2),
        "%"
    )

    print(f"Frame-weighted primary detection: {primary_rate:.2f}%")
    print(f"Frame-weighted V5 detection: {v5_rate:.2f}%")
    print(f"Overall improvement: {v5_rate - primary_rate:.2f} pp")

    for key in [
        "recovery_attempts",
        "recovered_frames",
        "recovered_hands",
        "feature_errors",
        "identity_corrections",
        "invalid_landmarks"
    ]:
        print(
            key.replace("_", " ").capitalize() + ":",
            sum(r[key] for r in results)
        )

    passed = (
        complete_videos == len(SAMPLES)
        and total_frames == expected_total
        and sum(r["feature_errors"] for r in results) == 0
        and sum(r["invalid_landmarks"] for r in results) == 0
    )

    print("\nRegression checks:", "PASS" if passed else "FAIL")
    print(f"Total time: {time.perf_counter() - start:.2f} seconds")
    print("V5 regression test completed.")


if __name__ == "__main__":
    main()
