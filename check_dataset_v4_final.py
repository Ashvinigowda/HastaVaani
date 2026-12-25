
import numpy as np
import json
from pathlib import Path
from collections import Counter


ROOT = Path("data/v4_samples_final")

files = sorted(ROOT.glob("*.npz"))

hand_rates = []
face_rates = []
two_hand_rates = []
durations = []
frame_counts = []
labels = Counter()

invalid = 0
low_hand = 0
low_face = 0

print("\nHASTAVAANI V4 DATASET QUALITY CHECK")
print("=" * 65)

for path in files:

    with np.load(path, allow_pickle=False) as data:

        x = data["features"]
        timestamps = data["timestamps"]

        label = str(data["label"].item())
        quality = json.loads(data["quality"].item())

        labels[label] += 1

        valid = (
            x.ndim == 2
            and x.shape[1] == 308
            and len(x) == len(timestamps)
            and np.isfinite(x).all()
            and np.isfinite(timestamps).all()
            and np.all(np.diff(timestamps) > 0)
        )

        if not valid:
            invalid += 1
            print("INVALID:", path.name)
            continue

        hand = quality["hand_detection"]
        face = quality["face_detection"]
        two_hand = quality["two_hand_detection"]

        hand_rates.append(hand)
        face_rates.append(face)
        two_hand_rates.append(two_hand)

        durations.append(quality["duration"])
        frame_counts.append(len(x))

        if hand < 0.70:
            low_hand += 1

        if face < 0.70:
            low_face += 1

        print(
            f"{label:20s} | "
            f"Frames: {len(x):3d} | "
            f"Hands: {hand:6.1%} | "
            f"Face: {face:6.1%}"
        )


def report(name, values):

    if not values:
        print(name, ": No valid samples")
        return

    print(f"\n{name}")
    print(f"  Average: {np.mean(values):.2%}")
    print(f"  Minimum: {np.min(values):.2%}")
    print(f"  Maximum: {np.max(values):.2%}")


print("\n" + "=" * 65)
print("DATASET SUMMARY")
print("=" * 65)

print("Total samples:", len(files))
print("Unique classes:", len(labels))
print("Invalid samples:", invalid)

report("Hand detection", hand_rates)
report("Face detection", face_rates)
report("Two-hand detection", two_hand_rates)

if durations:

    print("\nAverage duration:",
          round(np.mean(durations), 2), "seconds")

    print("Average frames:",
          round(np.mean(frame_counts), 2))

    print("Minimum frames:", min(frame_counts))
    print("Maximum frames:", max(frame_counts))

print("\nSamples with hand detection below 70%:", low_hand)
print("Samples with face detection below 70%:", low_face)

print("\nCLASS DISTRIBUTION")

for label, count in sorted(labels.items()):
    print(label, ":", count)

print("\nQuality check completed.")

