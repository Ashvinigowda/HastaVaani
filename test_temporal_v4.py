
import cv2
import numpy as np
from pathlib import Path

from tracker_v4_improved import TrackerV4Improved
from features_v4 import FeatureExtractorV4
from inference_v4 import InferenceV4

cv2.setNumThreads(1)

ROOT = Path("../include_extracted")
TARGET_FPS = 20

engine = InferenceV4()


def extract_video(path):

    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open {path}")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not np.isfinite(fps) or fps <= 0:
        fps = 25.0

    tracker = TrackerV4Improved(offline=True)
    tracker.face_interval = 1

    extractor = FeatureExtractorV4()

    features = []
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

            bucket = int(timestamp * TARGET_FPS + 1e-6)

            if bucket <= last_bucket:
                continue

            last_bucket = bucket

            h, w = frame.shape[:2]
            scale = 960 / max(h, w)

            frame = cv2.resize(
                frame,
                (round(w * scale), round(h * scale)),
                interpolation=(
                    cv2.INTER_AREA if scale < 1
                    else cv2.INTER_LINEAR
                )
            )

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
            timestamps.append(timestamp)

    finally:
        cap.release()
        tracker.close()

    return (
        np.asarray(features, dtype=np.float32),
        np.asarray(timestamps)
    )


def analyze_video(path, expected):

    features, timestamps = extract_video(path)

    total = len(features)

    print("\n" + "=" * 65)
    print("VIDEO:", path.name)
    print("EXPECTED:", expected)
    print("TOTAL FRAMES:", total)
    print("=" * 65)

    if total < 5:
        print("Not enough frames")
        return

    for fraction in [0.25, 0.50, 0.75, 1.00]:

        length = max(1, int(np.ceil(total * fraction)))

        sequence = features[:length]

        result = engine.predict(sequence)

        print(f"\nGESTURE COMPLETION: {fraction * 100:.0f}%")
        print("Frames:", length)

        print(
            "Duration:",
            round(timestamps[length - 1], 2),
            "seconds"
        )

        print("Prediction:", result["label"])
        print(
            f'Confidence: '
            f'{result["confidence"] * 100:.2f}%'
        )

        print("Top 3:")

        for item in result["top3"]:
            print(
                f'  {item["label"]}: '
                f'{item["confidence"] * 100:.2f}%'
            )

    print("\nHAND DETECTION:")

    for start, end in [
        (0, 0.25),
        (0.25, 0.50),
        (0.50, 0.75),
        (0.75, 1.00)
    ]:

        segment = features[
            int(total * start):int(total * end)
        ]

        if len(segment) == 0:
            continue

        detected = (
            (segment[:, 305] > 0.5)
            | (segment[:, 306] > 0.5)
        )

        print(
            f"{start * 100:.0f}-{end * 100:.0f}%: "
            f"{detected.mean() * 100:.2f}%"
        )


def main():

    thank_you = (
        ROOT
        / "Greetings_2of2"
        / "Greetings"
        / "55. Thank you"
        / "MVI_0008.MOV"
    )

    market_folders = sorted(
        p for p in ROOT.rglob("*")
        if p.is_dir()
        and "market" in p.name.lower()
    )

    if not market_folders:
        print("Market folder not found")
        return

    market_videos = sorted(
        p for p in market_folders[0].iterdir()
        if p.suffix.lower() in [".mov", ".mp4", ".avi"]
    )

    if not market_videos:
        print("Market videos not found")
        return

    analyze_video(thank_you, "thank_you")
    analyze_video(market_videos[0], "market")

    print("\nTEMPORAL TEST COMPLETED")


if __name__ == "__main__":
    main()
