
import numpy as np
import matplotlib.pyplot as plt
import csv
from pathlib import Path

from analyze_trajectory_v4 import analyze_video

DATA = Path("data")

ROOT = Path("../include_extracted")

GESTURES = ["thank_you", "market"]

dataset = np.load(
    DATA / "words_dataset_v3.npz",
    allow_pickle=True
)

splits = np.load(
    DATA / "words_splits_v3.npz"
)

import json

with open(
    DATA / "words_classes_v3.json",
    encoding="utf-8"
) as f:
    classes = json.load(f)


def main():

    rows = []

    selected = []

    for idx in splits["train"]:

        label = classes[int(dataset["y"][idx])]

        if label not in GESTURES:
            continue

        if str(dataset["origin"][idx]) != "INCLUDE":
            continue

        source = str(dataset["source"][idx])

        path = ROOT / source.replace("\\", "/")

        selected.append((label, path))

    print("Training videos selected:", len(selected))

    for i, (label, path) in enumerate(selected, 1):

        print(
            f"\n[{i}/{len(selected)}] "
            f"{label}: {path.name}"
        )

        try:

            timestamps, results = analyze_video(path)

            if len(timestamps) == 0:
                print("No frames extracted")
                continue

            values = np.concatenate([
                results["Left"],
                results["Right"]
            ], axis=0)

            valid = np.isfinite(values).all(axis=1)

            if not valid.any():
                print("No valid landmarks")
                continue

            values = values[valid]

            row = {
                "gesture": label,
                "video": str(path),
                "frames": len(timestamps),

                "min_wrist": float(
                    values[:, 0].min()
                ),

                "min_fingertip": float(
                    values[:, 1].min()
                ),

                "min_palm": float(
                    values[:, 2].min()
                ),

                "p10_wrist": float(
                    np.percentile(values[:, 0], 10)
                ),

                "p10_fingertip": float(
                    np.percentile(values[:, 1], 10)
                ),

                "p10_palm": float(
                    np.percentile(values[:, 2], 10)
                )
            }

            rows.append(row)

            print(
                "Minimum wrist:",
                round(row["min_wrist"], 4)
            )

            print(
                "Minimum fingertip:",
                round(row["min_fingertip"], 4)
            )

            print(
                "Minimum palm:",
                round(row["min_palm"], 4)
            )

        except Exception as e:

            print("Failed:", e)

    if not rows:
        print("No valid results")
        return

    output = "trajectory_validation_v4.csv"

    with open(
        output,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 60)
    print("TRAJECTORY VALIDATION SUMMARY")
    print("=" * 60)

    metrics = [
        "min_wrist",
        "min_fingertip",
        "min_palm",
        "p10_wrist",
        "p10_fingertip",
        "p10_palm"
    ]

    for gesture in GESTURES:

        group = [
            r for r in rows
            if r["gesture"] == gesture
        ]

        print("\nGesture:", gesture)
        print("Videos:", len(group))

        if not group:
            continue

        for metric in metrics:

            values = np.array([
                r[metric] for r in group
            ])

            print(f"\n{metric}")

            print(
                "Mean:",
                round(values.mean(), 4)
            )

            print(
                "Median:",
                round(np.median(values), 4)
            )

            print(
                "Minimum:",
                round(values.min(), 4)
            )

            print(
                "Maximum:",
                round(values.max(), 4)
            )

            print(
                "Std:",
                round(values.std(), 4)
            )

    fig, axes = plt.subplots(
        2, 3,
        figsize=(14, 8)
    )

    rng = np.random.default_rng(42)

    for ax, metric in zip(axes.flat, metrics):

        for j, gesture in enumerate(GESTURES):

            values = [
                r[metric] for r in rows
                if r["gesture"] == gesture
            ]

            if not values:
                continue

            x = j + rng.uniform(
                -0.08, 0.08, len(values)
            )

            ax.scatter(
                x,
                values,
                alpha=0.75
            )

            ax.hlines(
                np.median(values),
                j - 0.2,
                j + 0.2,
                linewidth=3
            )

        ax.set_xticks([0, 1])

        ax.set_xticklabels([
            "Thank you",
            "Market"
        ])

        ax.set_title(
            metric.replace("_", " ").title()
        )

        ax.set_ylabel(
            "Distance / face height"
        )

        ax.grid(alpha=0.3)

    fig.suptitle(
        "HastaVaani V4 - Multi-video Trajectory Validation"
    )

    plt.tight_layout()

    plt.savefig(
        "trajectory_validation_v4.png",
        dpi=160,
        bbox_inches="tight"
    )

    print("\nSuccessfully analyzed:", len(rows))
    print("Failed or skipped:", len(selected) - len(rows))
    print("CSV saved:", output)
    print("Graph saved: trajectory_validation_v4.png")

    plt.show()


if __name__ == "__main__":
    main()
