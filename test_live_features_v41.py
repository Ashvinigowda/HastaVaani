
import cv2
import time
import numpy as np

from tracker_v4_improved import TrackerV4Improved
from features_v41 import FeatureExtractorV41

cv2.setNumThreads(1)


def main():

    tracker = TrackerV4Improved(offline=False)
    tracker.face_interval = 4

    extractor = FeatureExtractorV41()

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        tracker.close()
        raise RuntimeError("Cannot open camera")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    fps = 0
    previous_time = time.perf_counter()

    print("V4.1 LIVE FEATURE TEST")
    print("Press Q to quit")
    print("Press R to reset motion history")

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            now = time.perf_counter()

            frame = cv2.flip(frame, 1)

            frame, hands, face = tracker.process(
                frame,
                now=now,
                draw=True
            )

            start = time.perf_counter()

            features = extractor.extract(
                hands,
                face,
                now=now
            )

            feature_ms = (
                time.perf_counter() - start
            ) * 1000

            instant_fps = 1 / max(
                now - previous_time,
                1e-6
            )

            fps = (
                instant_fps if fps == 0
                else 0.9 * fps + 0.1 * instant_fps
            )

            previous_time = now

            left_valid = (
                features[305] > 0.5
                and features[307] > 0.5
            )

            right_valid = (
                features[306] > 0.5
                and features[307] > 0.5
            )

            left_tip = (
                f"{features[308:313].min():.3f}"
                if left_valid else "N/A"
            )

            right_tip = (
                f"{features[321:326].min():.3f}"
                if right_valid else "N/A"
            )

            left_palm = (
                f"{features[315]:.3f}"
                if left_valid else "N/A"
            )

            right_palm = (
                f"{features[328]:.3f}"
                if right_valid else "N/A"
            )

            left_motion = (
                f"{np.linalg.norm(features[316:318]):.3f}"
                if left_valid else "N/A"
            )

            right_motion = (
                f"{np.linalg.norm(features[329:331]):.3f}"
                if right_valid else "N/A"
            )

            lines = [
                f"FPS: {fps:.1f}",
                f"Feature time: {feature_ms:.2f} ms",
                f"Feature dimension: {len(features)}",
                f"Finite: {np.isfinite(features).all()}",
                f"Hands: {len(hands)}/2",
                f"Face: {'Yes' if face is not None else 'No'}",
                f"Left fingertip-chin: {left_tip}",
                f"Right fingertip-chin: {right_tip}",
                f"Left palm-chin: {left_palm}",
                f"Right palm-chin: {right_palm}",
                f"Left motion: {left_motion}",
                f"Right motion: {right_motion}"
            ]

            # Separate panel avoids hiding landmarks
            panel = np.zeros(
                (frame.shape[0], 360, 3),
                dtype=np.uint8
            )

            for i, line in enumerate(lines):

                cv2.putText(
                    panel,
                    line,
                    (10, 25 + i * 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    1,
                    cv2.LINE_AA
                )

            display = np.hstack([frame, panel])

            cv2.imshow(
                "HastaVaani V4.1 Feature Test",
                display
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("r"):
                extractor.reset()
                print("Motion history reset")

    finally:

        cap.release()
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
