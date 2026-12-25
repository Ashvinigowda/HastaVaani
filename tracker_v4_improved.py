
import cv2
import mediapipe as mp
import numpy as np
import time
from hand_identity_v4 import HandIdentityV4


class TrackerV4Improved:

    def __init__(self, offline=False):

        self.offline = offline

        self.mp_hands = mp.solutions.hands
        self.mp_face = mp.solutions.face_mesh
        self.mp_draw = mp.solutions.drawing_utils

        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=1,
            min_detection_confidence=0.3,
            min_tracking_confidence=0.3
        )

        self.hand_fallback = self.mp_hands.Hands(
            static_image_mode=True,
            max_num_hands=2,
            model_complexity=1,
            min_detection_confidence=0.3
        )

        self.face_detector = (
            mp.solutions.face_detection.FaceDetection(
                model_selection=1,
                min_detection_confidence=0.3
            )
        )

        self.face_mesh = self.mp_face.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.3
        )

        self.clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        self.frame_count = 0
        self.hand_identity = HandIdentityV4()

        self.face_interval = 1 
        self.fallback_interval = 1 if offline else 3

        self.last_face = None
        self.last_face_time = None

    def enhance(self, rgb):

        lab = cv2.cvtColor(
            rgb, cv2.COLOR_RGB2LAB
        )

        lab[:, :, 0] = self.clahe.apply(
            lab[:, :, 0]
        )

        return cv2.cvtColor(
            lab, cv2.COLOR_LAB2RGB
        )

    def detect_face(self, rgb):

        result = self.face_detector.process(rgb)

        if not result.detections:
            return None

        detection = max(
            result.detections,
            key=lambda d: d.score[0]
        )

        box = (
            detection.location_data
            .relative_bounding_box
        )

        h, w = rgb.shape[:2]

        padding = 0.30

        x1 = max(
            0,
            int((box.xmin - box.width * padding) * w)
        )

        y1 = max(
            0,
            int((box.ymin - box.height * padding) * h)
        )

        x2 = min(
            w,
            int(
                (box.xmin + box.width * (1 + padding))
                * w
            )
        )

        y2 = min(
            h,
            int(
                (box.ymin + box.height * (1 + padding))
                * h
            )
        )

        if x2 <= x1 or y2 <= y1:
            return None

        crop = rgb[y1:y2, x1:x2]

        ch, cw = crop.shape[:2]

        scale = 384 / max(ch, cw)

        crop = cv2.resize(
            crop,
            (
                max(1, round(cw * scale)),
                max(1, round(ch * scale))
            ),
            interpolation=cv2.INTER_LINEAR
        )

        result = self.face_mesh.process(crop)

        if not result.multi_face_landmarks:
            return None

        landmarks = result.multi_face_landmarks[0]

        points = np.array(
            [[p.x, p.y, p.z]
             for p in landmarks.landmark],
            dtype=np.float32
        )

        # Convert ROI coordinates to full-frame
        # normalized coordinates.

        points[:, 0] = (
            points[:, 0] * cw + x1
        ) / w

        points[:, 1] = (
            points[:, 1] * ch + y1
        ) / h

        points[:, 2] *= cw / w

        return points

    def process(self, frame, now=None, draw=True):

        if now is None:
            now = time.perf_counter()

        self.frame_count += 1

        rgb = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        # Primary hand tracking

        result = self.hands.process(rgb)

        # Fallback if no hands are detected

        if (
            not result.multi_hand_landmarks
            and self.frame_count
            % self.fallback_interval == 0
        ):

            improved = self.enhance(rgb)

            result = self.hand_fallback.process(
                improved
            )

        hands_data = {}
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

        # ROI-based facial detection

        if (
            self.frame_count == 1
            or self.frame_count
            % self.face_interval == 0
        ):

            self.last_face = self.detect_face(rgb)
            self.last_face_time = now

        face_data = None

        if (
            self.last_face is not None
            and self.last_face_time is not None
            and 0 <= now - self.last_face_time <= 0.2
        ):

            face_data = self.last_face.copy()

        # Draw full-frame facial contours

        if draw and face_data is not None:

            h, w = frame.shape[:2]

            for a, b in self.mp_face.FACEMESH_CONTOURS:

                p1 = (
                    int(face_data[a, 0] * w),
                    int(face_data[a, 1] * h)
                )

                p2 = (
                    int(face_data[b, 0] * w),
                    int(face_data[b, 1] * h)
                )

                cv2.line(
                    frame,
                    p1,
                    p2,
                    (255, 180, 0),
                    1
                )

        h, w = frame.shape[:2]

        aspect = h / w

        for points in hands_data.values():
            points[:, 1] *= aspect

        if face_data is not None:
            face_data[:, 1] *= aspect

        return frame, hands_data, face_data

    def close(self):

        self.hands.close()
        self.hand_fallback.close()
        self.face_detector.close()
        self.face_mesh.close()
