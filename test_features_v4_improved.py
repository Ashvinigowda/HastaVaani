
import cv2
import time
import numpy as np

from tracker_v4_improved import TrackerV4Improved
from features_v4 import FeatureExtractorV4


def main():

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Unable to open camera")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    tracker = TrackerV4Improved()
    extractor = FeatureExtractorV4()

    fps = 0
    feature_ms = 0
    total_ms = 0

    previous_time = time.perf_counter()
    frame_count = 0

    print("HastaVaani V4 Feature Test")
    print("Press Q to exit")
    print("Press R to reset motion history")

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            frame = cv2.flip(frame, 1)

            start = time.perf_counter()

            frame, hands, face = tracker.process(frame)

            feature_start = time.perf_counter()

            features = extractor.extract(
                hands, face, now=start
            )

            end = time.perf_counter()

            feature_ms = (
                0.9 * feature_ms
                + 0.1 * (end - feature_start) * 1000
            )

            total_ms = (
                0.9 * total_ms
                + 0.1 * (end - start) * 1000
            )

            fps = (
                0.9 * fps
                + 0.1 / max(
                    end - previous_time, 0.0001
                )
            )

            previous_time = end
            frame_count += 1

            left = features[:121]
            right = features[121:242]

            left_speed = np.linalg.norm(
                left[94:97]
            )

            right_speed = np.linalg.norm(
                right[94:97]
            )

            left_angles = left[63:78] * 180
            right_angles = right[63:78] * 180

            valid = np.isfinite(features).all()

            info = [
                "HastaVaani V4 - Advanced Features",
                f"FPS: {fps:.1f}",
                f"Feature extraction: {feature_ms:.2f} ms",
                f"Total processing: {total_ms:.2f} ms",
                f"Feature dimension: {len(features)}",
                f"Valid features: {valid}",
                f"Hands: {len(hands)}/2",
                f"Face: {'Yes' if face is not None else 'No'}",
                f"Left motion: {left_speed:.3f}",
                f"Right motion: {right_speed:.3f}"
            ]

            cv2.rectangle(
                frame, (0, 0), (370, 248),
                (20, 30, 30), -1
            )

            for i, text in enumerate(info):

                cv2.putText(
                    frame,
                    text,
                    (10, 22 + i * 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 180),
                    1,
                    cv2.LINE_AA
                )

            if frame_count % 60 == 0:

                print(
                    f"FPS={fps:.1f} | "
                    f"Features={len(features)} | "
                    f"Extraction={feature_ms:.2f} ms | "
                    f"Valid={valid}"
                )

                if "Left" in hands:

                    print(
                        "Left index angles:",
                        np.round(left_angles[3:6], 1)
                    )

                if "Right" in hands:

                    print(
                        "Right index angles:",
                        np.round(right_angles[3:6], 1)
                    )

            cv2.imshow(
                "HastaVaani V4 Features", frame
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("r"):
                extractor.reset()
                print("Motion history reset")

    finally:

        tracker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

