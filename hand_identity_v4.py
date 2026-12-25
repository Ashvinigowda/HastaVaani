
import numpy as np
from itertools import permutations


class HandIdentityV4:

    def __init__(self):

        self.history = {}
        self.max_gap = 0.35
        self.labels = ("Left", "Right")

    def reset(self):

        self.history.clear()

    def assign(self, detections, now, aspect=1.0):

        # Remove outdated hand history
        self.history = {
            label: state
            for label, state in self.history.items()
            if 0 <= now - state["time"] <= self.max_gap
        }

        if not detections:
            return []

        detections = detections[:2]

        best_cost = float("inf")
        best_assignment = None

        for assignment in permutations(
            self.labels, len(detections)
        ):

            cost = 0.0

            for detection, label in zip(
                detections, assignment
            ):

                predicted = detection["label"]

                confidence = float(
                    np.clip(
                        detection["score"],
                        0.5,
                        0.999
                    )
                )

                probability = (
                    confidence
                    if predicted == label
                    else 1.0 - confidence
                )

                # Handedness classification cost
                cost -= 0.35 * np.log(
                    max(probability, 1e-6)
                )

                wrist = detection["points"][0, :2]

                # Temporal wrist consistency
                if label in self.history:

                    state = self.history[label]

                    old_wrist = state["wrist"]

                    dt = now - state["time"]

                    predicted_wrist = (
                        old_wrist
                        + state["velocity"] * dt
                    )

                    offset = (
                        wrist - predicted_wrist
                    ).copy()

                    offset[1] *= aspect

                    distance = np.linalg.norm(
                        offset
                    )

                    cost += 4.0 * min(
                        distance, 1.0
                    )

            if cost < best_cost:

                best_cost = cost
                best_assignment = assignment

        assigned = []

        for detection, label in zip(
            detections, best_assignment
        ):

            wrist = detection["points"][0, :2].copy()

            velocity = np.zeros(
                2, dtype=np.float32
            )

            if label in self.history:

                old = self.history[label]

                dt = now - old["time"]

                if 0.001 <= dt <= self.max_gap:

                    velocity = (
                        wrist - old["wrist"]
                    ) / dt

                    velocity = np.clip(
                        velocity, -3.0, 3.0
                    )

                    velocity = (
                        0.5 * velocity
                        + 0.5 * old["velocity"]
                    )

            self.history[label] = {
                "wrist": wrist,
                "velocity": velocity,
                "time": now
            }

            assigned.append(
                (label, detection)
            )

        return assigned
