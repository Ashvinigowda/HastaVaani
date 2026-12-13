import cv2
import numpy as np
import time

from pathlib import Path
from camera import HandTracker
from features import resample_with_gaps
from config import SEQ_LEN, CAM_DIM, WINDOW_SEC

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "data" / "unknown_test_samples.npz"

TARGET = 30

tracker = HandTracker()
cap = cv2.VideoCapture(0)

samples = []
buffer = []

if OUTPUT.exists():

    with np.load(OUTPUT) as old:
        samples = list(old["cam"])

print("Existing samples:", len(samples))

recording = False
start_time = 0

if not cap.isOpened():
    tracker.close()
    raise RuntimeError("Cannot open camera")


def save_samples():

    if samples:

        np.savez_compressed(
            OUTPUT,
            cam=np.asarray(
                samples, dtype=np.float32
            )
        )

        print("Saved samples:", len(samples))


try:

    while True:

        ok, frame = cap.read()

        if not ok:
            break

        now = time.monotonic()

        feat, results = tracker.process(frame)
        tracker.draw(frame, results)

        hand_present = feat is not None

        if recording:

            feature = (
                feat if hand_present
                else np.zeros(CAM_DIM, np.float32)
            )

            buffer.append(
                (feature, hand_present)
            )

            if now - start_time >= WINDOW_SEC:

                present = np.array(
                    [b[1] for b in buffer]
                )

                if (
                    len(buffer) >= 12
                    and present.mean() >= 0.5
                ):

                    cam = resample_with_gaps(
                        np.array(
                            [b[0] for b in buffer]
                        ),
                        present,
                        SEQ_LEN
                    )

                    if (
                        cam.shape == (SEQ_LEN, CAM_DIM)
                        and np.isfinite(cam).all()
                    ):

                        samples.append(cam)
                        save_samples()

                        print(
                            f"Collected: "
                            f"{len(samples)}/{TARGET}"
                        )

                else:

                    print(
                        "Sample rejected: "
                        "not enough hand landmarks"
                    )

                buffer.clear()
                recording = False

        frame = cv2.flip(frame, 1)

        cv2.putText(
            frame,
            f"Unknown samples: {len(samples)}/{TARGET}",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        status = (
            "Recording..."
            if recording
            else "SPACE: Record | Q: Save and Quit"
        )

        cv2.putText(
            frame,
            status,
            (15, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

        cv2.imshow(
            "HastaVaani - Unknown Data Collection",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if (
            key == 32
            and not recording
            and len(samples) < TARGET
        ):

            buffer.clear()
            start_time = time.monotonic()
            recording = True

        if len(samples) >= TARGET:

            print("Collection target reached!")
            break

finally:

    save_samples()
    cap.release()
    tracker.close()
    cv2.destroyAllWindows()

print("\nCollection completed")
print("Total samples:", len(samples))
print("Saved to:", OUTPUT)
