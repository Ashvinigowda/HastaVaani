import cv2
import numpy as np
import time
from collections import deque
from camera import HandTracker

tracker = HandTracker()
cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    tracker.close()
    raise RuntimeError("Cannot open webcam")

trails = [deque(maxlen=60), deque(maxlen=60)]

previous = None
previous_time = None

total_frames = 0
detected_frames = 0

start_time = time.monotonic()

print("Motion tracking diagnostic started")
print("Press C to clear trails")
print("Press Q to quit")

try:
    while True:

        ret, frame = cap.read()

        if not ret:
            break

        feat, results = tracker.process(frame)
        now = time.monotonic()

        tracker.draw(frame, results)

        total_frames += 1

        wrist_speed = 0.0
        finger_speed = 0.0
        hand_count = 0

        if feat is not None:

            detected_frames += 1

            hands = feat.reshape(2, 66)
            present = np.any(hands != 0, axis=1)

            hand_count = int(present.sum())

            h, w = frame.shape[:2]

            for i in range(2):

                if not present[i]:
                    trails[i].clear()
                    continue

                wrist = hands[i, 63:66]

                x = int(wrist[0] * w)
                y = int(wrist[1] * h)

                trails[i].append((x, y))

            if previous is not None:

                dt = max(now - previous_time, 1e-6)

                old_hands = previous.reshape(2, 66)
                old_present = np.any(
                    old_hands != 0, axis=1
                )

                valid = present & old_present

                if np.any(valid):

                    wrist_delta = (
                        hands[valid, 63:65]
                        - old_hands[valid, 63:65]
                    )

                    wrist_speed = float(
                        np.linalg.norm(
                            wrist_delta, axis=1
                        ).mean() / dt
                    )

                    finger_delta = (
                        hands[valid, :63]
                        - old_hands[valid, :63]
                    ).reshape(-1, 21, 3)

                    finger_speed = float(
                        np.linalg.norm(
                            finger_delta, axis=2
                        ).mean() / dt
                    )

            previous = feat.copy()
            previous_time = now

        else:
            previous = None
            previous_time = None

            for trail in trails:
                trail.clear()

        colors = [
            (0, 255, 0),
            (255, 150, 0)
        ]

        for i, trail in enumerate(trails):

            points = list(trail)

            for j in range(1, len(points)):

                cv2.line(
                    frame,
                    points[j - 1],
                    points[j],
                    colors[i],
                    3
                )

        elapsed = max(now - start_time, 1e-6)

        fps = total_frames / elapsed

        detection_rate = (
            detected_frames / total_frames
        ) * 100

        frame = cv2.flip(frame, 1)

        info = [
            f"FPS: {fps:.1f}",
            f"Hands: {hand_count}",
            f"Detection: {detection_rate:.1f}%",
            f"Wrist motion: {wrist_speed:.3f}",
            f"Finger motion: {finger_speed:.3f}"
        ]

        cv2.rectangle(
            frame,
            (0, 0),
            (330, 155),
            (20, 20, 20),
            -1
        )

        for i, text in enumerate(info):

            cv2.putText(
                frame,
                text,
                (10, 25 + i * 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

        cv2.imshow(
            "HastaVaani - Motion Diagnostic",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key == ord("c"):
            for trail in trails:
                trail.clear()

finally:

    cap.release()
    tracker.close()
    cv2.destroyAllWindows()

    print("\n===== MOTION TEST RESULTS =====")
    print("Total frames:", total_frames)
    print("Detected frames:", detected_frames)

    if total_frames:
        print(
            "Detection rate:",
            round(
                detected_frames / total_frames * 100,
                2
            ),
            "%"
        )

    print(
        "Average FPS:",
        round(
            total_frames /
            max(time.monotonic() - start_time, 1e-6),
            2
        )
    )