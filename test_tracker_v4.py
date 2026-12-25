import cv2
import time
from tracker_v4 import TrackerV4


def main():

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Unable to open camera.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    tracker = TrackerV4()

    previous_time = time.perf_counter()
    fps = 0
    processing_ms = 0

    print("HastaVaani V4 Tracker Started")
    print("Press Q to exit")

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            frame = cv2.flip(frame, 1)

            start = time.perf_counter()

            frame, hands, face = tracker.process(frame)

            end = time.perf_counter()

            processing_ms = (
                0.9 * processing_ms
                + 0.1 * (end - start) * 1000
            )

            current_fps = 1 / max(
                end - previous_time, 0.0001
            )

            fps = 0.9 * fps + 0.1 * current_fps
            previous_time = end

            face_status = (
                "Detected" if face is not None
                else "Not detected"
            )

            cv2.rectangle(
                frame, (0, 0), (340, 155),
                (20, 30, 30), -1
            )

            info = [
                "HastaVaani V4 - Live Tracking",
                f"FPS: {fps:.1f}",
                f"Processing: {processing_ms:.1f} ms",
                f"Hands: {len(hands)}/2",
                f"Face: {face_status}",
                f"Face landmarks: {len(face) if face is not None else 0}"
            ]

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

            cv2.imshow(
                "HastaVaani V4 Tracker", frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        tracker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
