
import cv2
import mediapipe as mp
import numpy as np
import time


class TrackerV4:

    def __init__(self):

        self.mp_hands = mp.solutions.hands
        self.mp_face = mp.solutions.face_mesh
        self.mp_draw = mp.solutions.drawing_utils

        # Hand tracking
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # Facial tracking
        self.face = self.mp_face.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.frame_count = 0
        self.face_interval = 3
        self.last_face = None
        self.last_face_time = 0

    def process(self, frame):

        self.frame_count += 1
        now = time.perf_counter()

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False

        hand_results = self.hands.process(rgb)

        # Process face on alternate frames
        if self.frame_count % self.face_interval == 0:
            self.last_face = self.face.process(rgb)
            self.last_face_time = now

        rgb.flags.writeable = True

        hands_data = {}
        face_data = None

        if hand_results.multi_hand_landmarks:

            for landmarks, handedness in zip(
                hand_results.multi_hand_landmarks,
                hand_results.multi_handedness
            ):

                label = handedness.classification[0].label

                points = np.array(
                    [[p.x, p.y, p.z]
                     for p in landmarks.landmark],
                    dtype=np.float32
                )

                hands_data[label] = points

                self.mp_draw.draw_landmarks(
                    frame,
                    landmarks,
                    self.mp_hands.HAND_CONNECTIONS
                )

                h, w = frame.shape[:2]

                x = int(points[0][0] * w)
                y = int(points[0][1] * h)

                cv2.putText(
                    frame, label, (x, y + 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2
                )

        if (
            self.last_face is not None
            and now - self.last_face_time < 0.3
            and self.last_face.multi_face_landmarks
        ):

            landmarks = self.last_face.multi_face_landmarks[0]

            face_data = np.array(
                [[p.x, p.y, p.z]
                 for p in landmarks.landmark],
                dtype=np.float32
            )

            self.mp_draw.draw_landmarks(
                image=frame,
                landmark_list=landmarks,
                connections=self.mp_face.FACEMESH_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=
                    self.mp_draw.DrawingSpec(
                        color=(255, 180, 0),
                        thickness=1,
                        circle_radius=1
                    )
            )

        return frame, hands_data, face_data

    def close(self):
        self.hands.close()
        self.face.close()
