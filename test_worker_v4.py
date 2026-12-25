
import time
import numpy as np

from inference_worker_v4 import InferenceWorkerV4

worker = InferenceWorkerV4()

features = np.zeros(
    (52, 308), dtype=np.float32
)

features[:, 305:308] = 1

submit_times = []

try:

    for i in range(30):

        start = time.perf_counter()

        worker.submit(features)

        submit_times.append(
            (time.perf_counter() - start) * 1000
        )

        time.sleep(0.05)

        result = worker.get_latest()

        if result and "error" in result:
            raise RuntimeError(result["error"])

    time.sleep(1)

    print("\nWORKER TEST RESULTS")

    print("Submitted:", worker.submitted)
    print("Completed:", worker.completed)
    print("Dropped:", worker.dropped)

    print(
        f"Average submission time: "
        f"{np.mean(submit_times):.3f} ms"
    )

    print(
        f"Maximum submission time: "
        f"{np.max(submit_times):.3f} ms"
    )

    result = worker.get_latest()

    print("\nLatest prediction:")

    if result:

        print(result)

        assert "error" not in result

    assert worker.completed > 0

    print("\nWORKER TEST PASSED")

finally:

    worker.close()
