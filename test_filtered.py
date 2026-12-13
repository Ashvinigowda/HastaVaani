
import csv
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
REPORTS = BASE / "evaluation"

with open(
    REPORTS / "word_calibration.json",
    encoding="utf-8"
) as f:
    calibration = json.load(f)

threshold = calibration["confidence_threshold"]
margin = calibration["margin_threshold"]

if margin != 0:
    raise ValueError(
        "Nonzero margin requires fresh model predictions."
    )

with open(
    REPORTS / "word_predictions.csv",
    encoding="utf-8-sig"
) as f:
    reader = csv.DictReader(f)
    rows = list(reader)

total = len(rows)

if total == 0:
    raise ValueError("No test predictions found")

correct = 0
accepted = 0
accepted_correct = 0
accepted_wrong = 0
rejected_correct = 0
rejected_wrong = 0

for row in rows:

    confidence = float(
        row["Confidence"].strip().replace("%", "")
    ) / 100

    is_correct = (
        row["Actual"] == row["Predicted"]
    )

    if is_correct:
        correct += 1

    if confidence >= threshold:

        accepted += 1

        if is_correct:
            accepted_correct += 1
        else:
            accepted_wrong += 1

    else:

        if is_correct:
            rejected_correct += 1
        else:
            rejected_wrong += 1

rejected = total - accepted

accuracy = (
    accepted_correct / accepted
    if accepted else 0
)

coverage = accepted / total

print("\n" + "=" * 50)
print("FILTERED WORD MODEL TEST RESULTS")
print("=" * 50)

print("Total test samples:", total)
print("Confidence threshold:", threshold)
print("Margin threshold:", margin)

print(f"\nOriginal accuracy: {correct / total:.2%}")

print("\nAccepted samples:", accepted)
print("Accepted correct:", accepted_correct)
print("Accepted wrong:", accepted_wrong)

print("\nRejected samples:", rejected)
print("Rejected correct:", rejected_correct)
print("Rejected wrong:", rejected_wrong)

print(f"\nAccepted accuracy: {accuracy:.2%}")
print(f"Coverage: {coverage:.2%}")
print(f"Rejection rate: {rejected / total:.2%}")

print(
    f"Correct and accepted / all samples: "
    f"{accepted_correct / total:.2%}"
)

result = {
    "model": "camera_words_v3.pt",
    "split": "test",
    "total_samples": total,
    "confidence_threshold": threshold,
    "margin_threshold": margin,
    "original_accuracy": correct / total,
    "accepted_accuracy": accuracy,
    "coverage": coverage,
    "accepted": accepted,
    "accepted_correct": accepted_correct,
    "accepted_wrong": accepted_wrong,
    "rejected": rejected,
    "rejected_correct": rejected_correct,
    "rejected_wrong": rejected_wrong
}

output = REPORTS / "filtered_test_results.json"

with open(output, "w", encoding="utf-8") as f:
    json.dump(result, f, indent=4)

print("\nResults saved to:", output)
print("Evaluation completed.")
