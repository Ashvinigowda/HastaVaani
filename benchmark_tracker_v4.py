import cv2
import time
import numpy as np

from tracker_v4_improved import TrackerV4Improved

cv2.setNumThreads(1)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    cap.release()
    cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot open camera")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

results = []

try:

    for interval in [1, 2, 3, 4]:

        tracker = TrackerV4Improved(offline=False)
        tracker.face_interval = interval

        times = []
        loop_times = []
        hand_count = 0
        face_count = 0
        both_count = 0
        processed = 0

        print(f"\nTesting face interval: {interval}")

        try:

            for i in range(110):

                loop_start = time.perf_counter()

                success, frame = cap.read()

                if not success:
                    break

                frame = cv2.flip(frame, 1)

                timestamp = time.perf_counter()

                start = time.perf_counter()

                _, hands, face = tracker.process(
                    frame,
                    now=timestamp,
                    draw=False
                )

                elapsed = (
                    time.perf_counter() - start
                ) * 1000

                # Ignore first 10 warm-up frames
                if i >= 10:

                    times.append(elapsed)

                    processed += 1
                    hand_count += int(len(hands) > 0)
                    both_count += int(len(hands) == 2)
                    face_count += int(face is not None)

                cv2.putText(
                    frame,
                    f"Interval: {interval} | {i+1}/110",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0),
                    2
                )

                cv2.imshow("Tracker Benchmark", frame)

                key = cv2.waitKey(1) & 0xFF

                if i >= 10:

                    loop_times.append(
                        (time.perf_counter() - loop_start)
                        * 1000
                    )

                if key == ord("q"):
                    break

        finally:

            tracker.close()

        if processed:

            results.append({
                "interval": interval,
                "average": np.mean(times),
                "median": np.median(times),
                "p95": np.percentile(times, 95),
                "fps": 1000 / np.mean(loop_times),
                "hands": hand_count / processed * 100,
                "both": both_count / processed * 100,
                "face": face_count / processed * 100
            })

        if processed < 100:
            break

finally:

    cap.release()
    cv2.destroyAllWindows()


print("\n" + "=" * 60)
print("TRACKER BENCHMARK RESULTS")
print("=" * 60)

for result in results:

    print(f"\nFace interval: {result['interval']}")
    print(f"Average: {result['average']:.2f} ms")
    print(f"Median : {result['median']:.2f} ms")
    print(f"P95    : {result['p95']:.2f} ms")
    print(f"FPS    : {result['fps']:.2f}")
    print(f"Hands  : {result['hands']:.2f}%")
    print(f"Both   : {result['both']:.2f}%")
    print(f"Face   : {result['face']:.2f}%")

print("\nBENCHMARK COMPLETED")