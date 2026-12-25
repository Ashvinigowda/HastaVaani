
import time
import numpy as np

from features_v4 import FeatureExtractorV4

FEATURE_DIM = 334
EPS = 1e-6

FINGERTIPS = [4, 8, 12, 16, 20]
PALM_POINTS = [0, 5, 9, 13, 17]


class FeatureExtractorV41(FeatureExtractorV4):

    def reset(self):

        super().reset()
        self.previous_relative = {}

    def extract_extra(self, hand, face, label, now):

        if hand is None or face is None:

            self.previous_relative.pop(label, None)

            return np.zeros(13, dtype=np.float32)

        hand = np.asarray(hand, dtype=np.float32)
        face = np.asarray(face, dtype=np.float32)

        chin = face[152, :2]

        face_scale = max(
            np.linalg.norm(face[10, :2] - chin),
            EPS
        )

        wrist = hand[0, :2]

        palm = hand[PALM_POINTS, :2].mean(axis=0)

        # 1. Fingertip-to-chin distances: 5

        fingertip_offsets = (
            hand[FINGERTIPS, :2] - chin
        ) / face_scale

        fingertip_distances = np.linalg.norm(
            fingertip_offsets,
            axis=1
        )

        # 2. Palm-to-chin relationship: 3

        palm_relative = (
            palm - chin
        ) / face_scale

        palm_features = np.array([
            palm_relative[0],
            palm_relative[1],
            np.linalg.norm(palm_relative)
        ], dtype=np.float32)

        # 3. Face-relative wrist position

        wrist_relative = (
            wrist - chin
        ) / face_scale

        # 4. Face-relative velocities: 4

        wrist_velocity = np.zeros(
            2, dtype=np.float32
        )

        palm_velocity = np.zeros(
            2, dtype=np.float32
        )

        if label in self.previous_relative:

            old_wrist, old_palm, old_time = (
                self.previous_relative[label]
            )

            dt = now - old_time

            if 0.001 <= dt <= 0.25:

                wrist_velocity = (
                    wrist_relative - old_wrist
                ) / dt

                palm_velocity = (
                    palm_relative - old_palm
                ) / dt

        self.previous_relative[label] = (
            wrist_relative.copy(),
            palm_relative.copy(),
            now
        )

        # 5. Hand size relative to face: 1

        hand_size = np.linalg.norm(
            hand[:, :2] - wrist,
            axis=1
        ).max() / face_scale

        extra = np.concatenate([

            fingertip_distances,    # 5
            palm_features,          # 3
            wrist_velocity,         # 2
            palm_velocity,          # 2
            [hand_size]             # 1

        ]).astype(np.float32)

        return np.nan_to_num(
            extra,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

    def extract(self, hands, face, now=None):

        if now is None:
            now = time.perf_counter()

        # Preserve original 308 features

        original = super().extract(
            hands, face, now
        )

        left_extra = self.extract_extra(
            hands.get("Left"),
            face,
            "Left",
            now
        )

        right_extra = self.extract_extra(
            hands.get("Right"),
            face,
            "Right",
            now
        )

        features = np.concatenate([

            original,       # 308
            left_extra,     # 13
            right_extra     # 13

        ]).astype(np.float32)

        assert features.shape == (FEATURE_DIM,)

        return features
