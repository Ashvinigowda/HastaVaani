
import cv2
import numpy as np
import mediapipe as mp
import time

from tracker_v4_improved import TrackerV4Improved


class TrackerV5:

    def __init__(self, offline=False):

        self.offline = offline

        self.primary = TrackerV4Improved(
            offline=offline
        )

        self.primary.face_interval = (
            1 if offline else 4
        )

        # Share the existing identity tracker.
        self.hand_identity = (
            self.primary.hand_identity
        )

        self.roi_detector = mp.solutions.hands.Hands(
            static_image_mode=True,
            max_num_hands=2,
            model_complexity=1,
            min_detection_confidence=0.3
        )

        self.connections = (
            mp.solutions.hands.HAND_CONNECTIONS
        )

        self.stats = {
            "frames": 0,
            "primary_detected": 0,
            "recovery_attempts": 0,
            "recovered_frames": 0,
            "recovered_hands": 0,
            "identity_corrections": 0,
            "invalid_landmarks": 0
        }

    # ======================================
    # WIDE ROI FROM FACE LANDMARKS
    # ======================================

    def get_roi(self, frame, face):

        if face is None:
            return None

        h, w = frame.shape[:2]

        face = np.asarray(face)

        if not np.isfinite(face).all():
            return None

        x = face[:, 0] * w
        y = face[:, 1] * w

        fx = float(x.min())
        fy = float(y.min())

        fw = float(x.max() - fx)
        fh = float(y.max() - fy)

        if fw < 5 or fh < 5:
            return None

        cx = fx + fw / 2

        x1 = max(0, int(cx - 3.5 * fw))
        x2 = min(w, int(cx + 3.5 * fw))

        y1 = max(0, int(fy - 1.5 * fh))
        y2 = min(h, int(fy + 6.0 * fh))

        if x2 <= x1 or y2 <= y1:
            return None

        return x1, y1, x2, y2

    # ======================================
    # LANDMARK VALIDATION
    # ======================================

    def valid_hand(self, points, aspect):

        if points.shape != (21, 3):
            return False

        if not np.isfinite(points).all():
            return False

        geometry = points[:, :2].copy()

        geometry[:, 1] *= aspect

        size = np.max(
            np.linalg.norm(
                geometry - geometry[0],
                axis=1
            )
        )

        if size < 0.005 or size > 0.8:
            return False

        return True

    # ======================================
    # ROI HAND DETECTION
    # ======================================

    def recover_hands(self, frame, face, now):

        bounds = self.get_roi(frame, face)

        if bounds is None:
            return {}

        x1, y1, x2, y2 = bounds

        crop = frame[y1:y2, x1:x2]

        if crop.size == 0:
            return {}

        h, w = frame.shape[:2]

        aspect = h / w

        ch, cw = crop.shape[:2]

        scale = 960 / max(ch, cw)

        resized = cv2.resize(
            crop,
            (
                max(1, int(cw * scale)),
                max(1, int(ch * scale))
            ),
            interpolation=(
                cv2.INTER_AREA
                if scale < 1
                else cv2.INTER_LINEAR
            )
        )

        rgb = cv2.cvtColor(
            resized,
            cv2.COLOR_BGR2RGB
        )

        result = self.roi_detector.process(rgb)

        detections = []

        if not result.multi_hand_landmarks:
            return {}

        if not result.multi_handedness:
            return {}

        for hand, handedness in zip(
            result.multi_hand_landmarks,
            result.multi_handedness
        ):

            classification = (
                handedness.classification[0]
            )

            points = np.array(
                [
                    [p.x, p.y, p.z]
                    for p in hand.landmark
                ],
                dtype=np.float32
            )

            # Map crop coordinates to full-frame
            # normalized coordinates.
            #
            # IMPORTANT:
            # y is normalized by HEIGHT here,
            # because HandIdentityV4 expects it.

            points[:, 0] = (
                points[:, 0] * cw + x1
            ) / w

            points[:, 1] = (
                points[:, 1] * ch + y1
            ) / h

            points[:, 2] *= cw / w

            if not self.valid_hand(
                points, aspect
            ):

                self.stats[
                    "invalid_landmarks"
                ] += 1

                continue

            detections.append({
                "label": classification.label,
                "score": float(
                    classification.score
                ),
                "points": points
            })

        # Use the SAME temporal identity history
        # as the primary tracker.

        assigned = self.hand_identity.assign(
            detections,
            now,
            aspect=aspect
        )

        recovered = {}

        for label, detection in assigned:

            if label != detection["label"]:

                self.stats[
                    "identity_corrections"
                ] += 1

            points = detection[
                "points"
            ].copy()

            # Convert to aspect-corrected
            # coordinates AFTER identity assignment.

            points[:, 1] *= aspect

            recovered[label] = points

        return recovered

    # ======================================
    # DRAW RECOVERED LANDMARKS
    # ======================================

    def draw_recovered(self, frame, hands):

        h, w = frame.shape[:2]

        for label, points in hands.items():

            pixels = [
                (
                    int(p[0] * w),
                    int(p[1] * w)
                )
                for p in points
            ]

            for a, b in self.connections:

                cv2.line(
                    frame,
                    pixels[a],
                    pixels[b],
                    (0, 165, 255),
                    2
                )

            for point in pixels:

                cv2.circle(
                    frame,
                    point,
                    3,
                    (0, 255, 255),
                    -1
                )

            cv2.putText(
                frame,
                f"ROI {label}",
                pixels[0],
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 165, 255),
                2
            )

        return frame

    # ======================================
    # MAIN TRACKING PIPELINE
    # ======================================

    def process(self, frame, now=None, draw=True):

        if now is None:
            now = time.perf_counter()

        self.stats["frames"] += 1

        display, hands, face = self.primary.process(
            frame.copy(),
            now=now,
            draw=draw
        )

        if len(hands) > 0:

            self.stats["primary_detected"] += 1

            return display, hands, face

        if face is None:

            return display, hands, face

        self.stats["recovery_attempts"] += 1

        recovered = self.recover_hands(
            frame,
            face,
            now
        )

        if recovered:

            hands = recovered

            self.stats["recovered_frames"] += 1

            self.stats["recovered_hands"] += len(
                recovered
            )

            if draw:

                display = self.draw_recovered(
                    display,
                    recovered
                )

        return display, hands, face

    # ======================================
    # UTILITIES
    # ======================================

    def get_stats(self):

        return self.stats.copy()

    def close(self):

        self.primary.close()
        self.roi_detector.close()
