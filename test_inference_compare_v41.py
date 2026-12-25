
import time
import numpy as np

from inference_compare_v41 import ComparativeInferenceV41

engine = ComparativeInferenceV41()

rng = np.random.default_rng(42)

print("\n" + "=" * 65)
print("COMPARATIVE INFERENCE VERIFICATION")
print("=" * 65)


# ==========================================
# CREATE SYNTHETIC FEATURES
# ==========================================

def create_features(frames):

    x = rng.normal(
        0, 0.1,
        size=(frames, 334)
    ).astype(np.float32)

    # Both hands and face present
    x[:, 305:308] = 1.0

    return x


features = create_features(52)


# ==========================================
# TEST 1: PREDICTION VERIFICATION
# ==========================================

print("\nTEST 1: MODEL PREDICTIONS")

results = engine.predict_all(features)

assert len(results) == 3

for name, result in results.items():

    assert result["label"] in engine.classes

    assert 0 <= result["confidence"] <= 1

    assert len(result["top3"]) == 3

    assert result["latency_ms"] >= 0

    print("\nModel:", name)
    print("Prediction:", result["label"])
    print(
        "Confidence:",
        round(result["confidence"] * 100, 2),
        "%"
    )
    print("Accepted:", result["accepted"])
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

print("\nTEST 1 PASSED")


# ==========================================
# TEST 2: NO HANDS
# ==========================================

print("\nTEST 2: NO HANDS DETECTED")

empty = np.zeros(
    (52, 334),
    dtype=np.float32
)

results = engine.predict_all(empty)

for name, result in results.items():

    assert result["label"] is None
    assert result["accepted"] is False
    assert result["confidence"] == 0

    print(name, ": Correctly rejected")

print("TEST 2 PASSED")


# ==========================================
# TEST 3: MISSING FACE AND HAND
# ==========================================

print("\nTEST 3: MISSING FACE AND LEFT HAND")

partial = create_features(52)

# Remove left hand
partial[:, 0:121] = 0
partial[:, 308:321] = 0
partial[:, 305] = 0

# Remove face
partial[:, 242:302] = 0
partial[:, 307] = 0

# Remove face-relative features
partial[:, 233:242] = 0
partial[:, 321:334] = 0

# Remove two-hand features
partial[:, 302:305] = 0

results = engine.predict_all(partial)

for name, result in results.items():

    assert result["label"] in engine.classes

    assert np.isfinite(result["confidence"])

    print(name, ": Valid prediction")

print("TEST 3 PASSED")


# ==========================================
# TEST 4: CPU LATENCY BENCHMARK
# ==========================================

print("\n" + "=" * 65)
print("CPU INFERENCE BENCHMARK")
print("=" * 65)

FRAME_COUNTS = [30, 52, 60, 100, 133]

WARMUP = 10
REPEATS = 50

for frames in FRAME_COUNTS:

    x = create_features(frames)

    print("\nSequence length:", frames)

    for name in engine.models:

        # Warmup
        for _ in range(WARMUP):

            engine.predict_model(name, x)

        latencies = []

        for _ in range(REPEATS):

            start = time.perf_counter()

            engine.predict_model(name, x)

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            latencies.append(elapsed)

        print("\n", name)

        print(
            "Mean:",
            round(np.mean(latencies), 2),
            "ms"
        )

        print(
            "Median:",
            round(np.median(latencies), 2),
            "ms"
        )

        print(
            "P95:",
            round(np.percentile(latencies, 95), 2),
            "ms"
        )


# ==========================================
# TEST 5: COMBINED INFERENCE LATENCY
# ==========================================

print("\n" + "=" * 65)
print("ALL THREE MODELS COMBINED")
print("=" * 65)

x = create_features(52)

for _ in range(WARMUP):

    engine.predict_all(x)

latencies = []

for _ in range(REPEATS):

    start = time.perf_counter()

    engine.predict_all(x)

    elapsed = (
        time.perf_counter() - start
    ) * 1000

    latencies.append(elapsed)

print(
    "Mean:",
    round(np.mean(latencies), 2),
    "ms"
)

print(
    "Median:",
    round(np.median(latencies), 2),
    "ms"
)

print(
    "P95:",
    round(np.percentile(latencies, 95), 2),
    "ms"
)

print("\n" + "=" * 65)
print("ALL INFERENCE TESTS COMPLETED")
print("=" * 65)
