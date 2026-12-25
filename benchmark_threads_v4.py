import torch
import numpy as np
import time

from inference_v4 import InferenceV4

engine = InferenceV4()

features = np.zeros(
    (52, 308), dtype=np.float32
)

features[:, 305:308] = 1

for threads in [1, 2, 4]:

    torch.set_num_threads(threads)

    print(f"\nCPU threads: {threads}")

    for _ in range(5):
        engine.predict(features)

    times = []

    for _ in range(30):

        start = time.perf_counter()

        engine.predict(features)

        times.append(
            (time.perf_counter() - start) * 1000
        )

    print(f"Average: {np.mean(times):.2f} ms")
    print(f"Median : {np.median(times):.2f} ms")
    print(f"P95    : {np.percentile(times, 95):.2f} ms")

print("\nBENCHMARK COMPLETED")