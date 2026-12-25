
import cv2
import mediapipe as mp
import numpy as np
import time
from pathlib import Path

ROOTS = {
    "INCLUDE": Path("../include_extracted"),
    "V2": Path("../isl_words")
}

CONFIGS = [
    ("Baseline", 640, 0.5, 0.5, False),
    ("Lower confidence", 640, 0.3, 0.3, False),
    ("Higher resolution", 960, 0.5, 0.5, False),
    ("Combined", 960, 0.3, 0.3, False),
    ("Combined + fallback", 960, 0.3, 0.3, True)
]

SAMPLES = sorted(
    Path("data/v4_samples").glob("*.npz")
)

CLAHE = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)


def preprocess(frame, size):

    h, w = frame.shape[:2]

    scale = min(size / w, size / h)

    frame = cv2.resize(
        frame,
        (
            max(1, round(w * scale)),
            max(1, round(h * scale))
        )
    )

    frame = cv2.flip(frame, 1)

    return cv2.cvtColor(
        frame, cv2.COLOR_BGR2RGB
    )


def enhance(rgb):

    lab = cv2.cvtColor(
        rgb, cv2.COLOR_RGB2LAB
    )

    lab[:, :, 0] = CLAHE.apply(
        lab[:, :, 0]
    )

    return cv2.cvtColor(
        lab, cv2.COLOR_LAB2RGB
    )


def evaluate_video(path, config):

    name, size, hand_conf, face_conf, fallback = config

    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        cap.release()
        return None

    hands = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=hand_conf,
        min_tracking_confidence=hand_conf
    )

    face = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=False,
        min_detection_confidence=face_conf,
        min_tracking_confidence=face_conf
    )

    hand_fallback = None
    face_fallback = None

    if fallback:

        hand_fallback = mp.solutions.hands.Hands(
            static_image_mode=True,
            max_num_hands=2,
            model_complexity=1,
            min_detection_confidence=0.3
        )

        face_fallback = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.3
        )

    total = 0
    hand_count = 0
    face_count = 0
    two_hand_count = 0

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not np.isfinite(fps) or fps <= 0:
        fps = 25.0

    frame_index = 0
    last_bucket = -1

    start = time.perf_counter()

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            timestamp = frame_index / fps
            frame_index += 1

            # Sample approximately 20 FPS
            bucket = int(timestamp * 20 + 1e-6)

            if bucket == last_bucket:
                continue

            last_bucket = bucket

            rgb = preprocess(frame, size)

            hand_result = hands.process(rgb)
            face_result = face.process(rgb)

            hand_landmarks = (
                hand_result.multi_hand_landmarks
            )

            face_landmarks = (
                face_result.multi_face_landmarks
            )

            if fallback:

                if not hand_landmarks or not face_landmarks:

                    improved = enhance(rgb)

                    if not hand_landmarks:

                        result = hand_fallback.process(
                            improved
                        )

                        hand_landmarks = (
                            result.multi_hand_landmarks
                        )

                    if not face_landmarks:

                        result = face_fallback.process(
                            improved
                        )

                        face_landmarks = (
                            result.multi_face_landmarks
                        )

            detected_hands = (
                len(hand_landmarks)
                if hand_landmarks else 0
            )

            total += 1

            hand_count += int(detected_hands > 0)

            two_hand_count += int(
                detected_hands == 2
            )

            face_count += int(
                bool(face_landmarks)
            )

    finally:

        cap.release()
        hands.close()
        face.close()

        if hand_fallback is not None:
            hand_fallback.close()

        if face_fallback is not None:
            face_fallback.close()

    elapsed = time.perf_counter() - start

    if total == 0:
        return None

    return [
        hand_count / total,
        face_count / total,
        two_hand_count / total,
        elapsed
    ]


videos = []

for sample in SAMPLES:

    with np.load(sample, allow_pickle=False) as data:

        origin = str(data["origin"].item())
        source = str(data["source"].item())

    path = ROOTS[origin] / source

    if path.exists():
        videos.append(path)


print("\nHASTAVAANI V4 DETECTION BENCHMARK")
print("Videos:", len(videos))
print("=" * 60)

summary = []

for config in CONFIGS:

    name = config[0]

    print("\nTesting:", name)

    results = []

    for i, path in enumerate(videos, 1):

        result = evaluate_video(path, config)

        if result is not None:

            results.append(result)

            print(
                f"[{i}/{len(videos)}] "
                f"Hands: {result[0]:.1%} | "
                f"Face: {result[1]:.1%}"
            )

    if results:

        results = np.asarray(results)

        summary.append([
            name,
            results[:, 0].mean(),
            results[:, 1].mean(),
            results[:, 2].mean(),
            results[:, 3].sum()
        ])


print("\n" + "=" * 75)
print("FINAL BENCHMARK RESULTS")
print("=" * 75)

print(
    f"{'Configuration':25s}"
    f"{'Hands':>10s}"
    f"{'Face':>10s}"
    f"{'Two hands':>12s}"
    f"{'Time':>12s}"
)

for name, hand, face, two, elapsed in summary:

    print(
        f"{name:25s}"
        f"{hand:10.2%}"
        f"{face:10.2%}"
        f"{two:12.2%}"
        f"{elapsed:11.2f}s"
    )

print("\nBenchmark completed.")
