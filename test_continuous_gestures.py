
import ast
import numpy as np
import pandas as pd

from pathlib import Path
from gesture_segmenter import GestureSegmenter


# Configuration

FPS = 20
RELEASE_SECONDS = 1.5

# Reuse existing model and video extraction functions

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


# Load existing labelled videos

videos = pd.read_csv(
    "evaluation/video_pipeline_results.csv"
)

# Use a single segmenter for the entire session

segmenter = GestureSegmenter()

expected_words = []
recognized_words = []

results = []

current_time = 0.0

total_segments = 0


def classify(sequence):

    global total_segments

    if sequence is None:
        return None

    total_segments += 1

    present = np.any(
        sequence != 0,
        axis=-1
    )

    label, confidence, margin = predict(
        sequence,
        present
    )

    status = segmenter.get_status()

    accepted = (
        confidence >= THRESHOLD
        and margin >= MARGIN_THRESHOLD
        and label != "idle"
    )

    print(
        f"  Prediction: {label} | "
        f"Confidence: {confidence:.1%} | "
        f"Duration: {status['last_duration']:.2f}s | "
        f"Reason: {status['last_reason']} | "
        f"Accepted: {accepted}"
    )

    if accepted:

        recognized_words.append(label)

        return label

    return None


def feed_release():

    global current_time

    outputs = []

    release_frames = int(
        RELEASE_SECONDS * FPS
    )

    for _ in range(release_frames):

        current_time += 1.0 / FPS

        sequence = segmenter.update(
            None,
            current_time
        )

        label = classify(sequence)

        if label is not None:

            outputs.append(label)

    return outputs


# Start continuous recognition session

print("=" * 65)
print("CONTINUOUS GESTURE RECOGNITION")
print("=" * 65)

print("Videos:", len(videos))
print("Confidence threshold:", THRESHOLD)
print("Release interval:", RELEASE_SECONDS)
print("Initial state:", segmenter.state)

try:

    for n, (_, row) in enumerate(
        videos.iterrows(), 1
    ):

        actual = str(row["Actual"])

        path = ROOT / str(row["Source"])

        print(
            f"\n[{n}/{len(videos)}] "
            f"Expected: {actual}",
            flush=True
        )

        frames = extract_video(path)

        if not frames:

            print("Video extraction failed")

            continue

        expected_words.append(actual)

        outputs = []

        initial_segments = total_segments

        initial_state = segmenter.state

        # Preserve video timing while maintaining
        # a continuous global clock.

        video_start = current_time + 1.0 / FPS

        first_timestamp = frames[0][0]

        for now, feature, present in frames:

            current_time = (
                video_start
                + now
                - first_timestamp
            )

            sequence = segmenter.update(
                feature if present else None,
                current_time
            )

            label = classify(sequence)

            if label is not None:

                outputs.append(label)

        # Simulate hands leaving the camera view.
        # Do not reset or flush the segmenter.

        outputs.extend(
            feed_release()
        )

        final_state = segmenter.state

        correct = outputs == [actual]

        print(
            "  Output:",
            " | ".join(outputs)
            if outputs else "NONE"
        )

        print(
            "  State:",
            initial_state,
            "->",
            final_state
        )

        print(
            "  Correct:",
            correct
        )

        results.append({

            "Sample": row["Sample"],

            "Expected": actual,

            "Recognized": (
                " | ".join(outputs)
                if outputs
                else "NONE"
            ),

            "Clean recognition": correct,

            "No output": len(outputs) == 0,

            "Wrong words": sum(
                label != actual
                for label in outputs
            ),

            "Duplicate words": max(
                0,
                outputs.count(actual) - 1
            ),

            "Segments": (
                total_segments
                - initial_segments
            ),

            "Initial state": initial_state,

            "Final state": final_state

        })

except KeyboardInterrupt:

    print("\nEvaluation interrupted.")


if not results:

    raise SystemExit("No results generated.")


# Calculate word error rate using edit distance

def word_error_rate(expected, predicted):

    n = len(expected)
    m = len(predicted)

    dp = np.zeros(
        (n + 1, m + 1),
        dtype=int
    )

    dp[:, 0] = np.arange(n + 1)
    dp[0, :] = np.arange(m + 1)

    for i in range(1, n + 1):

        for j in range(1, m + 1):

            cost = int(
                expected[i - 1]
                != predicted[j - 1]
            )

            dp[i, j] = min(

                dp[i - 1, j] + 1,

                dp[i, j - 1] + 1,

                dp[i - 1, j - 1] + cost

            )

    return (
        dp[n, m] / n
        if n else 0.0
    )


# Generate final evaluation

df = pd.DataFrame(results)

clean_accuracy = (
    df["Clean recognition"].mean() * 100
)

no_output = (
    df["No output"].mean() * 100
)

wrong_words = int(
    df["Wrong words"].sum()
)

duplicates = int(
    df["Duplicate words"].sum()
)

reset_success = (
    df["Final state"].eq("IDLE").mean() * 100
)

wer = word_error_rate(
    expected_words,
    recognized_words
) * 100


print("\n" + "=" * 65)
print("CONTINUOUS RECOGNITION RESULTS")
print("=" * 65)

print("Videos evaluated:", len(df))

print("Total segments:", total_segments)

print(
    f"Clean recognition: "
    f"{clean_accuracy:.2f}%"
)

print(
    f"No output: "
    f"{no_output:.2f}%"
)

print("Wrong words:", wrong_words)

print("Duplicate words:", duplicates)

print(
    f"Automatic reset success: "
    f"{reset_success:.2f}%"
)

print(
    f"Word error rate: "
    f"{wer:.2f}%"
)

print("\nExpected sequence:")

print(" -> ".join(expected_words))

print("\nRecognized sequence:")

print(" -> ".join(recognized_words))


# Save evaluation results

Path("evaluation").mkdir(
    exist_ok=True
)

df.to_csv(
    "evaluation/continuous_gesture_details.csv",
    index=False
)

summary = pd.DataFrame([{

    "Videos": len(df),

    "Total segments": total_segments,

    "Clean recognition (%)": clean_accuracy,

    "No output (%)": no_output,

    "Wrong words": wrong_words,

    "Duplicate words": duplicates,

    "Automatic reset (%)": reset_success,

    "Word error rate (%)": wer

}])

summary.to_csv(
    "evaluation/continuous_gesture_summary.csv",
    index=False
)

print("\nResults saved successfully.")
