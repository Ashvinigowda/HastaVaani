
from pathlib import Path


tracker_path = Path("tracker_v4_improved.py")
features_path = Path("features_v4.py")
importer_path = Path("import_dataset_v4_final.py")


def replace_checked(text, old, new):

    if text.count(old) != 1:

        raise RuntimeError(
            "Expected exactly one matching code block:\n"
            + old[:150]
        )

    return text.replace(old, new, 1)


tracker = tracker_path.read_text(encoding="utf-8-sig")
features = features_path.read_text(encoding="utf-8-sig")
importer = importer_path.read_text(encoding="utf-8-sig")


# 1. Import hand identity module

tracker = replace_checked(
    tracker,
    "import time",
    "import time\nfrom hand_identity_v4 import HandIdentityV4"
)


# 2. Initialize hand identity manager

tracker = replace_checked(
    tracker,
    "self.frame_count = 0",
    """self.frame_count = 0
        self.hand_identity = HandIdentityV4()"""
)


# 3. Replace original hand assignment

start = tracker.index(
    "        hands_data = {}"
)

end = tracker.index(
    "        # ROI-based facial detection",
    start
)

new_hand_block = """        hands_data = {}
        detections = []

        if (
            result.multi_hand_landmarks
            and result.multi_handedness
        ):

            for landmarks, handedness in zip(
                result.multi_hand_landmarks,
                result.multi_handedness
            ):

                classification = (
                    handedness.classification[0]
                )

                points = np.array(
                    [[p.x, p.y, p.z]
                     for p in landmarks.landmark],
                    dtype=np.float32
                )

                detections.append({
                    "label": classification.label,
                    "score": classification.score,
                    "points": points,
                    "landmarks": landmarks
                })

        h, w = frame.shape[:2]

        assigned = self.hand_identity.assign(
            detections,
            now,
            aspect=h / w
        )

        for label, detection in assigned:

            points = detection["points"]

            hands_data[label] = points.copy()

            if draw:

                self.mp_draw.draw_landmarks(
                    frame,
                    detection["landmarks"],
                    self.mp_hands.HAND_CONNECTIONS
                )

                x = int(points[0, 0] * w)
                y = int(points[0, 1] * h)

                cv2.putText(
                    frame,
                    label,
                    (x, y + 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

"""

tracker = (
    tracker[:start]
    + new_hand_block
    + tracker[end:]
)


# 4. Correct coordinate geometry
# Keep drawing coordinates unchanged.
# Convert returned coordinates to width-based units.

tracker = replace_checked(
    tracker,
    "        return frame, hands_data, face_data",
    """        h, w = frame.shape[:2]

        aspect = h / w

        for points in hands_data.values():
            points[:, 1] *= aspect

        if face_data is not None:
            face_data[:, 1] *= aspect

        return frame, hands_data, face_data"""
)


# 5. Correct wrist-to-wrist relationship

features = replace_checked(
    features,
    "two_hand = right[0] - left[0]",
    """offset = right[0, :2] - left[0, :2]

            two_hand = np.array([
                offset[0],
                offset[1],
                np.linalg.norm(offset)
            ], dtype=np.float32)"""
)


# 6. Use a separate dataset directory
# Never mix old and corrected feature geometry.

importer = replace_checked(
    importer,
    'OUTPUT = DATA / "v4_samples_final"',
    'OUTPUT = DATA / "v4_samples_v2"'
)


# Validate syntax before writing any files

compile(tracker, str(tracker_path), "exec")
compile(features, str(features_path), "exec")
compile(importer, str(importer_path), "exec")


tracker_path.write_text(
    tracker, encoding="utf-8"
)

features_path.write_text(
    features, encoding="utf-8"
)

importer_path.write_text(
    importer, encoding="utf-8"
)


print("=" * 50)
print("V4 PREPROCESSING UPGRADE COMPLETED")
print("=" * 50)

print("Hand identity consistency: Updated")
print("Coordinate geometry: Updated")
print("Two-hand relationship: Updated")
print("Feature dimension: 308")
print("New dataset: data/v4_samples_v2")
print("Original pilot samples: Preserved")
