
import numpy as np
import time
from inference_v4 import InferenceV4

engine = InferenceV4()

WARMUP = 5
REPEATS = 30

print("\nHastaVaani V4 CPU Benchmark")
print("=" * 60)

for frames in [30, 50, 60, 100, 133]:

    features = np.zeros(
        (frames, 308), dtype=np.float32
    )

    # Simulate hand and face presence
    features[:, 305] = 1
    features[:, 307] = 1

    print(f"\nSequence length: {frames} frames")

    # Warm-up
    for _ in range(WARMUP):
        engine.predict(features)

    times = []

    for _ in range(REPEATS):

        start = time.perf_counter()

        engine.predict(features)

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        times.append(elapsed)

    print(f"Average : {np.mean(times):.2f} ms")
    print(f"Median  : {np.median(times):.2f} ms")
    print(f"Minimum : {np.min(times):.2f} ms")
    print(f"Maximum : {np.max(times):.2f} ms")
    print(f"P95     : {np.percentile(times, 95):.2f} ms")

print("\nBENCHMARK COMPLETED")
