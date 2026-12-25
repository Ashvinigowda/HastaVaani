
import cv2
import time
import numpy as np

from collections import deque

from tracker_v4_improved import TrackerV4Improved
from features_v4 import FeatureExtractorV4
from inference_worker_v4 import InferenceWorkerV4

cv2.setNumThreads(1)

TARGET_FPS = 20
WINDOW_SECONDS = 2.6
PREDICT_INTERVAL = 0.20

MIN_FRAMES = 20
MAX_FRAMES = 133

worker = InferenceWorkerV4()

tracker = TrackerV4Improved(offline=False)
tracker.face_interval = 4

extractor = FeatureExtractorV4()

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    cap.release()
    cap = cv2.VideoCapture(0)

if not cap.isOpened():
    tracker.close()
    worker.close()
    raise RuntimeError("Cannot open camera")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

buffer = deque(maxlen=MAX_FRAMES)

last_sample = -1.0
last_prediction = -1.0

frame_count = 0
sample_count = 0

fps = 0.0
previous_time = time.perf_counter()
start_time = previous_time

print("\nHastaVaani V4 Live Prototype")
print("Press Q to quit")

try:

    while True:

        success, frame = cap.read()

        if not success:
            break

        now = time.perf_counter()

        frame = cv2.flip(frame, 1)

        _, hands, face = tracker.process(
            frame,
            now=now,
            draw=False
        )

        feature = extractor.extract(
            hands,
            face,
            now=now
        )

        # Limit feature sampling to approximately 20 FPS
        bucket = int(
            (now - start_time) * TARGET_FPS
        )

        if bucket > last_sample:

            buffer.append(
                (now, feature.copy())
            )

            last_sample = bucket
            sample_count += 1

        # Keep only the recent gesture window
        while (
            buffer
            and now - buffer[0][0] > WINDOW_SECONDS
        ):
            buffer.popleft()

        # Submit prediction without blocking camera
        if (
            len(buffer) >= MIN_FRAMES
            and now - last_prediction >= PREDICT_INTERVAL
            and len(hands) > 0
        ):

            sequence = np.asarray(
                [item[1] for item in buffer],
                dtype=np.float32
            )

            worker.submit(sequence)

            last_prediction = now

        result = worker.get_latest()

        current_time = time.perf_counter()

        dt = current_time - previous_time
        previous_time = current_time

        instantaneous_fps = 1.0 / max(dt, 1e-6)

        fps = (
            instantaneous_fps if fps == 0
            else 0.9 * fps + 0.1 * instantaneous_fps
        )

        frame_count += 1

        # Information panel
        cv2.rectangle(
            frame,
            (0, 0),
            (640, 125),
            (20, 20, 20),
            -1
        )

        def show(text, y, color=(255, 255, 255)):

            cv2.putText(
                frame,
                text,
                (12, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                1,
                cv2.LINE_AA
            )

        show(f"FPS: {fps:.1f}", 22)

        show(
            f"Hands: {len(hands)}/2 | "
            f"Face: {'Yes' if face is not None else 'No'}",
            45
        )

        show(
            f"Buffer: {len(buffer)} frames",
            68
        )

        show(
            f"Jobs: {worker.completed} | "
            f"Dropped: {worker.dropped}",
            91
        )

        if result and "error" in result:

            show(
                "Inference error",
                114,
                (0, 0, 255)
            )

        elif (
            result
            and len(hands) > 0
            and result.get("label")
            and current_time - result.get(
                "timestamp", 0
            ) < 0.5
        ):

            label = result["label"].replace("_", " ")

            confidence = result["confidence"] * 100

            color = (
                (0, 255, 0)
                if result["accepted"]
                else (0, 200, 255)
            )

            show(
                f"Candidate: {label} ({confidence:.1f}%)",
                114,
                color
            )

        else:

            show(
                "Waiting for gesture...",
                114
            )

        cv2.imshow(
            "HastaVaani V4 - Live Prototype",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    elapsed = time.perf_counter() - start_time

    cap.release()
    tracker.close()
    worker.close()

    cv2.destroyAllWindows()

    print("\nLIVE TEST SUMMARY")
    print("Frames processed:", frame_count)
    print("Features sampled:", sample_count)

    print(
        f"Average FPS: "
        f"{frame_count / max(elapsed, 1e-6):.2f}"
    )

    print(
        f"Effective feature FPS: "
        f"{sample_count / max(elapsed, 1e-6):.2f}"
    )

    print("Submitted:", worker.submitted)
    print("Completed:", worker.completed)
    print("Dropped:", worker.dropped)

    print("\nLIVE TEST COMPLETED")
