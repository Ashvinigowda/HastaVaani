
import threading
import queue
import numpy as np
import time

from inference_v4 import InferenceV4


class InferenceWorkerV4:

    def __init__(self):

        self.engine = InferenceV4()

        self.input_queue = queue.Queue(maxsize=1)

        self.lock = threading.Lock()
        self.stop_event = threading.Event()

        self.latest_result = None

        self.submitted = 0
        self.completed = 0
        self.dropped = 0

        # Warm up the model before starting
        dummy = np.zeros(
            (52, 308), dtype=np.float32
        )

        dummy[:, 305:308] = 1

        for _ in range(5):
            self.engine.predict(dummy)

        self.thread = threading.Thread(
            target=self._run,
            daemon=True
        )

        self.thread.start()

        print("V4 inference worker started")

    def submit(self, features):

        if self.stop_event.is_set():
            return

        sequence = np.asarray(
            features, dtype=np.float32
        ).copy()

        job = {
            "features": sequence,
            "submitted_at": time.perf_counter()
        }

        # Keep only the newest pending sequence
        try:

            self.input_queue.put_nowait(job)

        except queue.Full:

            try:
                self.input_queue.get_nowait()
                self.dropped += 1
            except queue.Empty:
                pass

            self.input_queue.put_nowait(job)

        self.submitted += 1

    def _run(self):

        while not self.stop_event.is_set():

            try:

                job = self.input_queue.get(
                    timeout=0.1
                )

            except queue.Empty:
                continue

            try:

                result = self.engine.predict(
                    job["features"]
                )

                result["total_latency_ms"] = (
                    time.perf_counter()
                    - job["submitted_at"]
                ) * 1000

                result["timestamp"] = (
                    time.perf_counter()
                )

                with self.lock:

                    self.latest_result = result
                    self.completed += 1

            except Exception as error:

                with self.lock:

                    self.latest_result = {
                        "error": str(error),
                        "accepted": False
                    }

    def get_latest(self):

        with self.lock:

            if self.latest_result is None:
                return None

            return self.latest_result.copy()

    def close(self):

        self.stop_event.set()
        self.thread.join()

        print("Inference worker stopped")
