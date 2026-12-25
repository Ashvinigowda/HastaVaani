
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from tracker_v4_improved import TrackerV4Improved

cv2.setNumThreads(1)

ROOT = Path("../include_extracted")
TARGET_FPS = 20
FINGERTIPS = [4, 8, 12, 16, 20]
PALM_POINTS = [0, 5, 9, 13, 17]


def analyze_video(path):

    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open {path}")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not np.isfinite(fps) or fps <= 0:
        fps = 25.0

    tracker = TrackerV4Improved(offline=True)
    tracker.face_interval = 1

    timestamps = []

    results = {
        "Left": [],
        "Right": []
    }

    frame_index = 0
    last_bucket = -1

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            timestamp = frame_index / fps
            frame_index += 1

            bucket = int(timestamp * TARGET_FPS + 1e-6)

            if bucket <= last_bucket:
                continue

            last_bucket = bucket

            h, w = frame.shape[:2]
            scale = 960 / max(h, w)

            frame = cv2.resize(
                frame,
                (round(w * scale), round(h * scale)),
                interpolation=(
                    cv2.INTER_AREA if scale < 1
                    else cv2.INTER_LINEAR
                )
            )

            frame = cv2.flip(frame, 1)

            _, hands, face = tracker.process(
                frame,
                now=timestamp,
                draw=False
            )

            timestamps.append(timestamp)

            for label in ["Left", "Right"]:

                hand = hands.get(label)

                if hand is None or face is None:

                    results[label].append(
                        [np.nan, np.nan, np.nan]
                    )

                    continue

                chin = face[152, :2]

                face_scale = max(
                    np.linalg.norm(
                        face[10, :2] - chin
                    ),
                    1e-6
                )

                wrist = hand[0, :2]

                palm = hand[
                    PALM_POINTS, :2
                ].mean(axis=0)

                tips = hand[FINGERTIPS, :2]

                wrist_distance = (
                    np.linalg.norm(wrist - chin)
                    / face_scale
                )

                tip_distance = (
                    np.linalg.norm(
                        tips - chin,
                        axis=1
                    ).min() / face_scale
                )

                palm_distance = (
                    np.linalg.norm(palm - chin)
                    / face_scale
                )

                results[label].append([
                    wrist_distance,
                    tip_distance,
                    palm_distance
                ])

    finally:

        cap.release()
        tracker.close()

    return (
        np.asarray(timestamps),
        {
            label: np.asarray(values)
            for label, values in results.items()
        }
    )


def main():

    thank_you = (
        ROOT
        / "Greetings_2of2"
        / "Greetings"
        / "55. Thank you"
        / "MVI_0008.MOV"
    )

    market_matches = list(
        ROOT.rglob("MVI_3323.MOV")
    )

    market_matches = [
        p for p in market_matches
        if "market" in p.parent.name.lower()
    ]

    if not market_matches:
        raise FileNotFoundError(
            "Market video not found"
        )

    videos = [
        ("Thank you", thank_you),
        ("Market", market_matches[0])
    ]

    fig, axes = plt.subplots(
        2, 2,
        figsize=(13, 8),
        sharey=True
    )

    for row, (gesture, path) in enumerate(videos):

        print("\nAnalyzing:", gesture)
        print("Video:", path.name)

        timestamps, results = analyze_video(path)

        if len(timestamps) == 0:
            print("No frames extracted")
            continue

        for col, label in enumerate(["Left", "Right"]):

            values = results[label]
            ax = axes[row, col]

            ax.plot(
                timestamps,
                values[:, 0],
                label="Wrist"
            )

            ax.plot(
                timestamps,
                values[:, 1],
                label="Closest fingertip"
            )

            ax.plot(
                timestamps,
                values[:, 2],
                label="Palm center"
            )

            ax.set_title(f"{gesture} - {label} hand")
            ax.set_xlabel("Time (seconds)")
            ax.set_ylabel("Distance / face height")
            ax.grid(alpha=0.3)
            ax.legend()

            valid = np.isfinite(values[:, 1])

            print(f"\n{label} hand")

            print(
                "Valid frames:",
                valid.sum(),
                "/",
                len(values)
            )

            if valid.any():

                print(
                    "Minimum wrist distance:",
                    round(np.nanmin(values[:, 0]), 4)
                )

                print(
                    "Minimum fingertip distance:",
                    round(np.nanmin(values[:, 1]), 4)
                )

                print(
                    "Minimum palm distance:",
                    round(np.nanmin(values[:, 2]), 4)
                )

    fig.suptitle(
        "HastaVaani V4 - Hand-to-Chin Trajectory Analysis",
        fontsize=15
    )

    plt.tight_layout()

    output = "trajectory_comparison_v4.png"

    plt.savefig(
        output,
        dpi=160,
        bbox_inches="tight"
    )

    print("\nGraph saved:", output)

    plt.show()


if __name__ == "__main__":
    main()
