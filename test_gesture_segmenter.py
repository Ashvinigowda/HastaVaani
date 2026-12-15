
import ast
import numpy as np
import pandas as pd

from pathlib import Path
from gesture_segmenter import GestureSegmenter


# Reuse the previous experiment's setup and functions

source = Path("test_sliding_window.py")

tree = ast.parse(
    source.read_text(encoding="utf-8-sig")
)

setup = []

for node in tree.body:

    if isinstance(node, ast.Assign):

        if any(
            isinstance(t, ast.Name)
            and t.id == "results"
            for t in node.targets
        ):
            break

    setup.append(node)

namespace = {
    "__name__": "__diagnostic__"
}

exec(
    compile(
        ast.Module(
            body=setup,
            type_ignores=[]
        ),
        str(source),
        "exec"
    ),
    namespace
)

predict = namespace["predict"]
extract_video = namespace["extract_video"]

ROOT = namespace["ROOT"]
THRESHOLD = namespace["THRESHOLD"]
MARGIN_THRESHOLD = namespace["MARGIN_THRESHOLD"]

videos = pd.read_csv(
    "evaluation/video_pipeline_results.csv"
)

results = []


def evaluate(frames, actual, flush_at_end):

    segmenter = GestureSegmenter()

    accepted = []
    candidates = []

    segment_count = 0

    def classify(sequence):

        nonlocal segment_count

        if sequence is None:
            return

        segment_count += 1

        present = np.any(
            sequence != 0,
            axis=-1
        )

        label, confidence, margin = predict(
            sequence,
            present
        )

        status = segmenter.get_status()

        passed = (
            confidence >= THRESHOLD
            and margin >= MARGIN_THRESHOLD
            and label != "idle"
        )

        candidates.append({
            "label": label,
            "confidence": confidence,
            "duration": status["last_duration"],
            "quality": status["last_quality"],
            "reason": status["last_reason"],
            "accepted": passed
        })

        if passed:
            accepted.append(label)

    # Feed original video frames sequentially

    for now, feature, present in frames:

        sequence = segmenter.update(
            feature if present else None,
            now
        )

        classify(sequence)

    # Simulate the signer lowering their hands
    # after completing a gesture.

    if not flush_at_end:

        last_time = frames[-1][0]

        # Simulate 1.5 seconds without visible hands
        # at approximately 20 FPS.

        for i in range(1, 31):

            now = last_time + i * 0.05

            sequence = segmenter.update(
                None,
                now
            )

            classify(sequence)

    else:

        classify(segmenter.flush())

    # Return results for either evaluation mode

    return {

        "Segments": segment_count,

        "Raw correct": any(
            c["label"] == actual
            for c in candidates
        ),

        "Accepted correct": actual in accepted,

        "Clean recognition": accepted == [actual],

        "No output": len(accepted) == 0,

        "Wrong words": sum(
            label != actual
            for label in accepted
        ),

        "Output": (
            " | ".join(accepted)
            if accepted
            else "NONE"
        ),

        "Candidates": candidates
    }


print("Model loaded")
print("Videos:", len(videos))
print("Threshold:", THRESHOLD)

try:

    for n, (_, row) in enumerate(
        videos.iterrows(), 1
    ):

        actual = str(row["Actual"])

        path = ROOT / str(row["Source"])

        print(
            f"\n[{n}/{len(videos)}] "
            f"Actual: {actual}",
            flush=True
        )

        frames = extract_video(path)

        if not frames:

            print("Extraction failed")
            continue

        print(
            f"Duration: {frames[-1][0]:.2f}s"
        )

        for mode, flush in [
            ("Automatic with release", False),
            ("With end flush", True)
        ]:

            result = evaluate(
                frames,
                actual,
                flush
            )

            print(f"\nMode: {mode}")

            for c in result["Candidates"]:

                print(
                    f"  Prediction: {c['label']} | "
                    f"Confidence: {c['confidence']:.1%} | "
                    f"Duration: {c['duration']:.2f}s | "
                    f"Detection: {c['quality']:.1%} | "
                    f"End reason: {c['reason']} | "
                    f"Accepted: {c['accepted']}"
                )

            print(
                "Final output:",
                result["Output"]
            )

            result.update({

                "Sample": row["Sample"],

                "Actual": actual,

                "Mode": mode,

                "Video duration": frames[-1][0]

            })

            results.append(result)

except KeyboardInterrupt:

    print("\nEvaluation interrupted.")

if not results:

    raise SystemExit("No results generated.")

df = pd.DataFrame(results)

Path("evaluation").mkdir(exist_ok=True)

df.to_csv(
    "evaluation/gesture_segmentation_release_details.csv",
    index=False
)

summary = []

for mode in [
    "Automatic with release",
    "With end flush"
]:

    group = df[df["Mode"] == mode]

    if group.empty:
        continue

    summary.append({

        "Mode": mode,

        "Videos": len(group),

        "Raw correct (%)":
            group["Raw correct"].mean() * 100,

        "Accepted correct (%)":
            group["Accepted correct"].mean() * 100,

        "Clean recognition (%)":
            group["Clean recognition"].mean() * 100,

        "No output (%)":
            group["No output"].mean() * 100,

        "Wrong words":
            group["Wrong words"].sum(),

        "Average segments":
            group["Segments"].mean()

    })

report = pd.DataFrame(summary)

report.to_csv(
    "evaluation/gesture_segmentation_release_summary.csv",
    index=False
)

print("\n" + "=" * 65)
print("GESTURE SEGMENTATION EVALUATION")
print("=" * 65)

print(
    report.round(2).to_string(index=False)
)

print("\nPrevious sliding-window baseline: 23.33%")
print("Previous automatic segmentation: 0.00%")
print("Previous end-flush recognition: 66.67%")
print("Results saved successfully.")
