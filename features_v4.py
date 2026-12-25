
import numpy as np
import time
from itertools import combinations


FEATURE_DIM = 308
EPS = 1e-6

FINGERTIPS = [4, 8, 12, 16, 20]

FINGERS = [
    [0, 1, 2, 3, 4],
    [0, 5, 6, 7, 8],
    [0, 9, 10, 11, 12],
    [0, 13, 14, 15, 16],
    [0, 17, 18, 19, 20]
]

FACE_IDS = [
    1, 10, 152, 33, 133,
    362, 263, 70, 105, 107,
    336, 334, 300, 61, 291,
    13, 14, 0, 17, 199
]

FACE_ANCHORS = [10, 1, 152]


def unit_vector(v):
    return v / max(np.linalg.norm(v), EPS)


def joint_angle(a, b, c):

    v1 = unit_vector(a - b)
    v2 = unit_vector(c - b)

    cosine = np.clip(
        np.dot(v1, v2), -1.0, 1.0
    )

    return np.arccos(cosine) / np.pi


class FeatureExtractorV4:

    def __init__(self):
        self.reset()

    def reset(self):

        self.previous = {}
        self.previous_time = {}

    def extract_hand(self, hand, label, face, now):

        if hand is None:

            self.previous.pop(label, None)
            self.previous_time.pop(label, None)

            return np.zeros(121, dtype=np.float32)

        hand = np.asarray(
            hand, dtype=np.float32
        ).reshape(21, 3)

        # 1. Wrist-relative hand landmarks
        wrist = hand[0].copy()

        relative = hand - wrist

        scale = max(
            np.linalg.norm(relative, axis=1).max(),
            EPS
        )

        normalized = relative / scale

        # 2. Finger joint angles
        angles = []

        for finger in FINGERS:

            for i in range(1, 4):

                angles.append(
                    joint_angle(
                        hand[finger[i - 1]],
                        hand[finger[i]],
                        hand[finger[i + 1]]
                    )
                )

        # 3. Pairwise fingertip distances
        distances = []

        for a, b in combinations(FINGERTIPS, 2):

            distances.append(
                np.linalg.norm(
                    normalized[a] - normalized[b]
                )
            )

        # 4. Palm orientation
        palm_normal = unit_vector(
            np.cross(
                hand[5] - wrist,
                hand[17] - wrist
            )
        )

        # 5. Motion features
        wrist_velocity = np.zeros(
            3, dtype=np.float32
        )

        finger_velocity = np.zeros(
            (5, 3), dtype=np.float32
        )

        if label in self.previous:

            dt = now - self.previous_time[label]

            if 0.001 <= dt <= 0.25:

                old_wrist, old_tips = (
                    self.previous[label]
                )

                wrist_velocity = (
                    wrist - old_wrist
                ) / dt

                finger_velocity = (
                    normalized[FINGERTIPS] - old_tips
                ) / dt

        self.previous[label] = (
            wrist.copy(),
            normalized[FINGERTIPS].copy()
        )

        self.previous_time[label] = now

        # 6. Hand-to-face spatial relationships
        face_relative = np.zeros(
            (3, 3), dtype=np.float32
        )

        if face is not None:

            face_scale = max(
                np.linalg.norm(
                    face[10, :2] - face[152, :2]
                ),
                EPS
            )

            # Hand and face depth coordinates
            # have different reference origins.
            # Use image-plane offsets and distance.
            for i, idx in enumerate(FACE_ANCHORS):

                offset = (
                    wrist[:2] - face[idx, :2]
                ) / face_scale

                face_relative[i] = [
                    offset[0],
                    offset[1],
                    np.linalg.norm(offset)
                ]

        return np.concatenate([

            normalized.flatten(),       # 63
            angles,                     # 15
            distances,                  # 10
            palm_normal,                # 3
            wrist,                      # 3
            wrist_velocity,             # 3
            finger_velocity.flatten(),  # 15
            face_relative.flatten()     # 9

        ]).astype(np.float32)

    def extract_face(self, face):

        if face is None:

            return np.zeros(
                60, dtype=np.float32
            )

        selected = face[FACE_IDS].copy()

        nose = face[1].copy()

        scale = max(
            np.linalg.norm(
                face[10, :2] - face[152, :2]
            ),
            EPS
        )

        selected = (selected - nose) / scale

        return selected.flatten().astype(
            np.float32
        )

    def extract(self, hands, face, now=None):

        if now is None:
            now = time.perf_counter()

        left = hands.get("Left")
        right = hands.get("Right")

        left_features = self.extract_hand(
            left, "Left", face, now
        )

        right_features = self.extract_hand(
            right, "Right", face, now
        )

        face_features = self.extract_face(face)

        # Relationship between both wrists
        two_hand = np.zeros(
            3, dtype=np.float32
        )

        if left is not None and right is not None:

            offset = right[0, :2] - left[0, :2]

            two_hand = np.array([
                offset[0],
                offset[1],
                np.linalg.norm(offset)
            ], dtype=np.float32)

        # Explicit missing-landmark indicators
        presence = np.array([

            float(left is not None),
            float(right is not None),
            float(face is not None)

        ], dtype=np.float32)

        features = np.concatenate([

            left_features,     # 121
            right_features,    # 121
            face_features,     # 60
            two_hand,          # 3
            presence           # 3

        ]).astype(np.float32)

        features = np.nan_to_num(
            features,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        assert features.shape == (FEATURE_DIM,)

        return features
