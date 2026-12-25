
import cv2
import time
import json
import numpy as np

from pathlib import Path
from datetime import datetime

from tracker_v4_improved import TrackerV4Improved
from features_v41 import FeatureExtractorV41
from inference_compare_v41 import ComparativeInferenceV41


# ==========================================
# CONFIGURATION
# ==========================================

TARGET_FPS = 20
MAX_RESOLUTION = 960
RECORD_SECONDS = 3

SIGNS = [
    "thank_you",
    "market",
    "hello",
    "help",
    "please",
    "unknown"
]

OUTPUT = Path("webcam_comparison_v41")

OUTPUT.mkdir(exist_ok=True)

SESSION_ID = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

RESULT_FILE = OUTPUT / f"results_{SESSION_ID}.json"

cv2.setNumThreads(1)


# ==========================================
# RESIZE FRAME
# ==========================================

def resize_frame(frame):

    h, w = frame.shape[:2]

    scale = MAX_RESOLUTION / max(h, w)

    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    interpolation = (
        cv2.INTER_AREA
        if scale < 1
        else cv2.INTER_LINEAR
    )

    return cv2.resize(
        frame,
        (new_w, new_h),
        interpolation=interpolation
    )


# ==========================================
# ANALYZE RECORDED GESTURE
# ==========================================

def analyze(recorded, engine, expected, trial):

    tracker = TrackerV4Improved(offline=True)

    tracker.face_interval = 1

    extractor = FeatureExtractorV41()

    features = []
    timestamps = []

    last_bucket = -1

    start = time.perf_counter()

    print("\nExtracting gesture features...")

    try:

        for timestamp, frame in recorded:

            bucket = int(
                timestamp * TARGET_FPS + 1e-6
            )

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

            vector = extractor.extract(
                hands,
                face,
                now=timestamp
            )

            features.append(vector)
            timestamps.append(timestamp)

    finally:

        tracker.close()

    if len(features) < 5:

        print("Not enough frames recorded.")

        return None

    features = np.asarray(
        features,
        dtype=np.float32
    )

    assert features.shape[1] == 334

    assert np.isfinite(features).all()

    hand_present = (
        (features[:, 305] > 0.5)
        | (features[:, 306] > 0.5)
    )

    face_present = features[:, 307] > 0.5

    hand_detection = float(
        hand_present.mean() * 100
    )

    face_detection = float(
        face_present.mean() * 100
    )

    duration = (
        timestamps[-1] - timestamps[0]
    )

    effective_fps = (
        (len(timestamps) - 1) / duration
        if duration > 0
        else 0
    )

    extraction_ms = (
        time.perf_counter() - start
    ) * 1000

    results = engine.predict_all(features)

    print("\n" + "=" * 65)
    print("GESTURE COMPARISON")
    print("=" * 65)

    print("Trial:", trial)
    print("Expected:", expected)
    print("Frames:", len(features))
    print("Effective FPS:", round(effective_fps, 2))
    print("Hand detection:", round(hand_detection, 2), "%")
    print("Face detection:", round(face_detection, 2), "%")
    print("Extraction time:", round(extraction_ms, 2), "ms")

    for name, result in results.items():

        if expected == "unknown":

            correct = not result["accepted"]

        else:

            correct = result["label"] == expected

        result["correct"] = bool(correct)

        print("\n" + "-" * 50)

        print("MODEL:", name)
        print("Predicted:", result["label"])

        print(
            "Confidence:",
            round(result["confidence"] * 100, 2),
            "%"
        )

        print("Accepted:", result["accepted"])
        print("Correct:", correct)

        print(
            "Latency:",
            round(result["latency_ms"], 2),
            "ms"
        )

        print("Top 3:")

        for item in result["top3"]:

            print(
                " ",
                item["label"],
                round(item["confidence"] * 100, 2),
                "%"
            )

    feature_file = OUTPUT / (
        f"{SESSION_ID}_{trial:03d}_{expected}.npz"
    )

    np.savez_compressed(
        feature_file,
        features=features,
        timestamps=np.asarray(timestamps),
        expected=expected
    )

    print("\nFeatures saved:", feature_file)

    return {
        "trial": trial,
        "expected": expected,
        "frames": len(features),
        "effective_fps": effective_fps,
        "hand_detection": hand_detection,
        "face_detection": face_detection,
        "extraction_ms": extraction_ms,
        "feature_file": str(feature_file),
        "models": results
    }


# ==========================================
# SAVE SESSION RESULTS
# ==========================================

def save_results(results):

    temporary = RESULT_FILE.with_suffix(".tmp")

    with open(temporary, "w") as f:

        json.dump(results, f, indent=2)

    temporary.replace(RESULT_FILE)


# ==========================================
# MAIN WEBCAM APPLICATION
# ==========================================

def main():

    engine = ComparativeInferenceV41()

    # Warm up all models

    print("\nWarming up models...")

    dummy = np.zeros(
        (52, 334),
        dtype=np.float32
    )

    dummy[:, 305:308] = 1.0

    for _ in range(3):

        engine.predict_all(dummy)

    cap = cv2.VideoCapture(
        0, cv2.CAP_DSHOW
    )

    if not cap.isOpened():

        cap.release()

        cap = cv2.VideoCapture(0)

    if not cap.isOpened():

        print("Unable to open webcam.")

        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    sign_index = 0
    recording = False

    recorded = []
    session_results = []

    record_start = 0
    trial = 0

    print("\nCONTROLS")
    print("SPACE: Record gesture")
    print("N: Next sign")
    print("B: Previous sign")
    print("Q: Quit")

    try:

        while True:

            ok, frame = cap.read()

            if not ok:
                break

            now = time.perf_counter()

            preview = cv2.flip(frame, 1)

            expected = SIGNS[sign_index]

            count = sum(
                row["expected"] == expected
                for row in session_results
            )

            cv2.putText(
                preview,
                f"Expected: {expected}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            cv2.putText(
                preview,
                f"Completed trials: {count}",
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            if recording:

                elapsed = now - record_start

                if elapsed < RECORD_SECONDS:

                    recorded.append(
                        (elapsed, frame.copy())
                    )

                    remaining = max(
                        0,
                        RECORD_SECONDS - elapsed
                    )

                    cv2.putText(
                        preview,
                        f"RECORDING: {remaining:.1f}s",
                        (15, 95),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2
                    )

                else:

                    recording = False

                    cv2.putText(
                        preview,
                        "ANALYZING...",
                        (15, 95),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 255),
                        2
                    )

                    cv2.imshow(
                        "HastaVaani V4.1 Comparison",
                        preview
                    )

                    cv2.waitKey(1)

                    trial += 1

                    result = analyze(
                        recorded,
                        engine,
                        expected,
                        trial
                    )

                    if result is not None:

                        session_results.append(result)

                        save_results(session_results)

                    recorded.clear()

                    print("\nReady for next recording.")

            else:

                cv2.putText(
                    preview,
                    "SPACE: Record | N/B: Sign | Q: Quit",
                    (15, preview.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1
                )

            cv2.imshow(
                "HastaVaani V4.1 Comparison",
                preview
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):

                break

            if not recording:

                if key == ord("n"):

                    sign_index = (
                        sign_index + 1
                    ) % len(SIGNS)

                elif key == ord("b"):

                    sign_index = (
                        sign_index - 1
                    ) % len(SIGNS)

                elif key == 32:

                    recorded = []

                    record_start = time.perf_counter()

                    recording = True

                    print(
                        "\nRecording:",
                        SIGNS[sign_index]
                    )

    finally:

        cap.release()

        cv2.destroyAllWindows()

        save_results(session_results)

        print("\nSession completed.")
        print("Total trials:", len(session_results))
        print("Results saved:", RESULT_FILE)


if __name__ == "__main__":

    main()
