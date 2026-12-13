"""Webcam hand tracking with MediaPipe (up to two hands)."""

import cv2
import numpy as np
from features import hands_to_features


class HandTracker:
    def __init__(self, static=False):
        import mediapipe as mp

        self.mp = mp

        self.hands = mp.solutions.hands.Hands(
            static_image_mode=static,
            max_num_hands=2,
            model_complexity=1,
            min_detection_confidence=0.3,
            min_tracking_confidence=0.3
        )

        self.draw_utils = mp.solutions.drawing_utils

    def process(self, frame_bgr):
        """Returns (features or None, raw_results)."""

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self.hands.process(rgb)

        if not res.multi_hand_landmarks:
            return None, res

        hands = [
            np.array(
                [[p.x, p.y, p.z] for p in h.landmark],
                dtype=np.float32
            )
            for h in res.multi_hand_landmarks
        ]

        return hands_to_features(hands), res

    def draw(self, frame, res):
        if res.multi_hand_landmarks:
            for h in res.multi_hand_landmarks:
                self.draw_utils.draw_landmarks(
                    frame,
                    h,
                    self.mp.solutions.hands.HAND_CONNECTIONS
                )

    def close(self):
        self.hands.close()