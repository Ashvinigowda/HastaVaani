
import time
import cv2
import torch
import numpy as np

from inference_v4 import InferenceV4
from tracker_v4_improved import TrackerV4Improved
from features_v4 import FeatureExtractorV4

torch.set_num_threads(2)
cv2.setNumThreads(1)

engine = InferenceV4()

dummy = np.zeros((52, 308), dtype=np.float32)
dummy[:, 305:308] = 1


def benchmark_model(name, features):

    for _ in range(5):
        engine.predict(features)

    times = []

    for _ in range(20):

        start = time.perf_counter()

        engine.predict(features)

        times.append(
            (time.perf_counter() - start) * 1000
        )

    print(f"\n{name}")
    print(f"Average: {np.mean(times):.2f} ms")
    print(f"Median : {np.median(times):.2f} ms")
    print(f"P95    : {np.percentile(times, 95):.2f} ms")


benchmark_model("BEFORE TRACKING", dummy)

tracker = TrackerV4Improved(offline=False)
tracker.face_interval = 4
extractor = FeatureExtractorV4()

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

tracking_times = []
feature_times = []
inference_times = []
loop_times = []

buffer = []
count = 0

print("\nCamera profiling started")
print("Keep your face and hands visible")
print("Move your hands naturally")
print("Press Q to stop early")

try:

    while count < 200:

        loop_start = time.perf_counter()

        success, frame = cap.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)

        timestamp = time.perf_counter()

        start = time.perf_counter()

        frame, hands, face = tracker.process(
            frame,
            now=timestamp,
            draw=False
        )

        tracking_times.append(
            (time.perf_counter() - start) * 1000
        )

        start = time.perf_counter()

        feature = extractor.extract(
            hands,
            face,
            now=timestamp
        )

        feature_times.append(
            (time.perf_counter() - start) * 1000
        )

        buffer.append(feature)

        if len(buffer) > 52:
            buffer.pop(0)

        count += 1

        if len(buffer) == 52 and count % 5 == 0:

            sequence = np.asarray(
                buffer, dtype=np.float32
            )

            # Use synthetic input if hands are absent
            # so the model forward pass still runs.
            if not np.any(sequence[:, 305:307] > 0.5):
                sequence = dummy

            result = engine.predict(sequence)

            inference_times.append(
                result["latency_ms"]
            )

        cv2.putText(
            frame,
            f"Profiling: {count}/200",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.imshow("HastaVaani V4 Profiling", frame)

        key = cv2.waitKey(1) & 0xFF

        loop_times.append(
            (time.perf_counter() - loop_start) * 1000
        )

        if key == ord("q"):
            break

finally:

    cap.release()
    tracker.close()
    cv2.destroyAllWindows()


def report(name, values):

    if not values:
        print(f"{name}: No measurements")
        return

    print(f"\n{name}")
    print(f"Average: {np.mean(values):.2f} ms")
    print(f"Median : {np.median(values):.2f} ms")
    print(f"P95    : {np.percentile(values, 95):.2f} ms")


print("\n" + "=" * 50)
print("PIPELINE PROFILING RESULTS")
print("=" * 50)

report("Hand and face tracking", tracking_times)
report("Feature extraction", feature_times)
report("Inference during tracking", inference_times)
report("Complete processing loop", loop_times)

if loop_times:
    print(
        f"\nEffective FPS: "
        f"{1000 / np.mean(loop_times):.2f}"
    )

benchmark_model("AFTER TRACKING", dummy)

print("\nPROFILING COMPLETED")
