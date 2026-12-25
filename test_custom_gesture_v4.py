import cv2
import time
import numpy as np

from tracker_v4_improved import TrackerV4Improved
from features_v4 import FeatureExtractorV4
from inference_v4 import InferenceV4

cv2.setNumThreads(1)

TARGET_FPS = 20
MAX_RESOLUTION = 960
RECORD_SECONDS = 3


def resize_frame(frame):
    h, w = frame.shape[:2]
    scale = MAX_RESOLUTION / max(h, w)

    return cv2.resize(
        frame,
        (round(w * scale), round(h * scale)),
        interpolation=(
            cv2.INTER_AREA if scale < 1
            else cv2.INTER_LINEAR
        )
    )


def analyze(recorded, engine):

    tracker = TrackerV4Improved(offline=True)
    tracker.face_interval = 1

    extractor = FeatureExtractorV4()

    features = []
    last_bucket = -1

    try:
        for timestamp, frame in recorded:

            bucket = int(timestamp * TARGET_FPS)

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
        tracker.close()

    features = np.asarray(
        features, dtype=np.float32
    )

    if len(features) < 5:
        print("Not enough recorded frames")
        return

    
    result = engine.predict(features)

    print("\nTEMPORAL RESAMPLING TEST")
    print("=" * 50)

    original_length = len(features)

    print("Original frames:", original_length)

    for target_length in [30, 45, 60, 75]:

        indices = np.rint(
            np.linspace(
                0,
                original_length - 1,
                target_length
            )
        ).astype(int)

        resampled = features[indices]

        prediction = engine.predict(resampled)

        print(f"\nResampled frames: {target_length}")
        print("Prediction:", prediction["label"])
        print(
            f'Confidence: '
            f'{prediction["confidence"] * 100:.2f}%'
        )

        for item in prediction["top3"]:
            print(
                f'  {item["label"]}: '
                f'{item["confidence"] * 100:.2f}%'
            )

    print("=" * 50)

    print("\nTEMPORAL WEBCAM ANALYSIS")

    print("=" * 50)

    total = len(features)

    for fraction in [0.25, 0.50, 0.75, 1.00]:

        length = max(1, int(np.ceil(total * fraction)))

        partial = engine.predict(features[:length])

        print(f"\nCompletion: {fraction * 100:.0f}%")
        print("Frames:", length)
        print("Prediction:", partial["label"])
        print(f'Confidence: {partial["confidence"] * 100:.2f}%')

        for item in partial["top3"]:
            print(
                f'  {item["label"]}: '
                f'{item["confidence"] * 100:.2f}%'
            )

    print("=" * 50)

    hand_rate = np.mean(
        (features[:, 305] > 0.5)
        | (features[:, 306] > 0.5)
    )

    face_rate = np.mean(
        features[:, 307] > 0.5
    )

    print("\n" + "=" * 50)
    print("CUSTOM GESTURE TEST")
    print("=" * 50)

    print("Expected: thank_you")
    print("Predicted:", result["label"])
    print(f'Confidence: {result["confidence"] * 100:.2f}%')
    print("Accepted:", result["accepted"])
    print("Frames:", len(features))
    print(f"Hand detection: {hand_rate * 100:.2f}%")
    print(f"Face detection: {face_rate * 100:.2f}%")

    print("\nTOP 3 PREDICTIONS")

    for item in result["top3"]:
        print(
            f'{item["label"]}: '
            f'{item["confidence"] * 100:.2f}%'
        )

    print("=" * 50)


def main():

    engine = InferenceV4()

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise RuntimeError("Cannot open camera")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    recorded = []
    recording = False
    start = 0

    print("\nPress SPACE to record")
    print("Perform Thank you once")
    print("Press Q to quit")

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            now = time.perf_counter()
            preview = cv2.flip(frame, 1)

            if recording:

                elapsed = now - start

                recorded.append(
                    (elapsed, frame.copy())
                )

                message = (
                    f"RECORDING: "
                    f"{max(0, RECORD_SECONDS - elapsed):.1f}s"
                )

                color = (0, 0, 255)

                if elapsed >= RECORD_SECONDS:

                    recording = False

                    cv2.putText(
                        preview,
                        "Analyzing gesture...",
                        (15, 70),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 255),
                        2
                    )

                    cv2.imshow(
                        "V4 Controlled Gesture Test",
                        preview
                    )

                    cv2.waitKey(1)

                    print("\nAnalyzing recorded gesture...")

                    analyze(recorded, engine)
                    recorded.clear()

            else:

                message = "SPACE: Record | Q: Quit"
                color = (0, 255, 0)

            cv2.putText(
                preview,
                message,
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2
            )

            cv2.imshow(
                "V4 Controlled Gesture Test",
                preview
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == 32 and not recording:

                recorded.clear()
                recording = True
                start = time.perf_counter()

    finally:

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()