import collections
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from config import (
    SIGNS, SIGN_TEXT, SEQ_LEN,
    WINDOW_SEC, GLOVE_DIM, CAM_DIM
)

from camera import HandTracker
from gesture_segmenter import GestureSegmenter
from features import resample_with_gaps
from models import SignNet
from speech import Speaker
from translations import translate
from sentence import build_sentence, raw_sentence


BASE = Path(__file__).resolve().parent


class RecognitionEngine:

    def __init__(self, checkpoint, threshold=0.75):

        self.threshold = float(threshold)
        self.margin_threshold = 0.0
        self.calibrated = False

        self.model_path = Path(checkpoint)

        if not self.model_path.exists():
            raise FileNotFoundError(self.model_path)

        print("Loading:", self.model_path)

        ck = torch.load(
            self.model_path,
            map_location="cpu",
            weights_only=False
        )

        self.classes = list(ck.get("classes", SIGNS))

        self.n_classes = ck.get(
            "n_classes", len(self.classes)
        )

        if len(self.classes) != self.n_classes:
            raise ValueError("Class count mismatch")

        if ck.get("mode", "camera") != "camera":
            raise ValueError("Camera checkpoint required")

        self.net = SignNet(
            mode="camera",
            n_classes=self.n_classes
        )

        self.net.load_state_dict(ck["state"])
        self.net.eval()

        self.cm = np.asarray(
            ck["cm"], dtype=np.float32
        )

        self.cs = np.asarray(
            ck["cs"], dtype=np.float32
        )

        self.is_alphabet = all(
            len(str(c)) == 1
            for c in self.classes
        )

        self.load_calibration()

        self.segmenter = (
            None if self.is_alphabet
            else GestureSegmenter()
        )

        # Stability configuration

        self.required_predictions = 3

        self.stable_duration = (
            0.4 if self.is_alphabet else 0.6
        )

        self.cooldown = (
            0.5 if self.is_alphabet else 0.8
        )

        self.release_duration = 0.6

        self.candidate_label = None
        self.candidate_since = None
        self.last_prediction_time = None
        self.last_accept_time = float("-inf")

        self.tracker = HandTracker()
        self.speaker = Speaker()

        self.buffer = collections.deque()

        self.recent = collections.deque(
            maxlen=self.required_predictions
        )

        self.words = []

        self.last_word = None
        self.no_hand_since = None

        self.frame_count = 0
        self.label = ""
        self.confidence = 0.0
        self.margin = 0.0

        self.auto_speak = True

        print("Model ready")
        print("Classes:", self.n_classes)
        print("Confidence threshold:", self.threshold)
        print("Margin threshold:", self.margin_threshold)
        print("Calibrated:", self.calibrated)

        print("\nStability settings")
        print("Required predictions:",
              self.required_predictions)
        print("Stable duration:", self.stable_duration)
        print("Cooldown:", self.cooldown)
        print("Release duration:", self.release_duration)

    # ============== CALIBRATION ==============

    def load_calibration(self):

        if self.is_alphabet:

            self.threshold = 0.95
            self.margin_threshold = 0.0
            self.calibrated = True

            print(
                "Alphabet calibration loaded successfully"
            )

            return

        if self.model_path.name != "camera_words_v3.pt":
            return

        calibration_path = (
            BASE / "evaluation" / "word_calibration.json"
        )

        if not calibration_path.exists():

            print("Calibration file not found")
            print("Using default confidence threshold")
            return

        try:

            with open(
                calibration_path,
                "r",
                encoding="utf-8"
            ) as f:

                settings = json.load(f)

            threshold = float(
                settings["confidence_threshold"]
            )

            margin = float(
                settings["margin_threshold"]
            )

            if not (
                0 <= threshold <= 1
                and 0 <= margin <= 1
            ):
                raise ValueError("Invalid calibration values")

            self.threshold = threshold
            self.margin_threshold = margin
            self.calibrated = True

            print("Word calibration loaded successfully")

        except Exception as e:

            print("Calibration loading error:", e)

    # ============== NORMALIZATION ==============

    def normalize(self, x):

        mask = np.any(
            x != 0,
            axis=-1,
            keepdims=True
        )

        std = np.maximum(self.cs, 1e-6)

        return np.where(
            mask,
            (x - self.cm) / std,
            0
        ).astype(np.float32)

    # ============== DISPLAY LABEL ==============

    def display_word(self, label):

        if self.is_alphabet:
            return str(label).upper()

        return str(label).replace("_", " ")

    def translated_label(self):
        if not self.label:
            return ""
        text = self.display_word(self.label)
        if self.is_alphabet or self.label not in self.classes:
            return text
        return translate(text, self.speaker.language)

    # ============== RESET STABILITY ==============

    def reset_stability(self):

        self.recent.clear()
        self.candidate_label = None
        self.candidate_since = None
        self.last_prediction_time = None

    def reset_prediction(self):

        self.label = ""
        self.confidence = 0.0
        self.margin = 0.0

        self.reset_stability()

    # ============== PROCESS FRAME ==============

    def process_frame(self, frame):

        now = time.monotonic()

        feat, results = self.tracker.process(frame)

        self.tracker.draw(frame, results)

        hand_present = feat is not None

        if not self.is_alphabet:
            return self.process_word_frame(
                frame, feat, now
            )

        if hand_present:

            self.no_hand_since = None

        else:

            self.reset_prediction()

            if self.no_hand_since is None:
                self.no_hand_since = now

            if (
                now - self.no_hand_since
                >= self.release_duration
            ):

                self.last_word = None
                self.buffer.clear()

        cam_feature = (
            feat if hand_present
            else np.zeros(CAM_DIM, np.float32)
        )

        self.buffer.append(
            (now, cam_feature, hand_present)
        )

        while (
            self.buffer
            and now - self.buffer[0][0] > WINDOW_SEC
        ):
            self.buffer.popleft()

        self.frame_count += 1

        if (
            self.frame_count % 4 == 0
            and len(self.buffer) >= 12
            and hand_present
        ):

            present = np.array([
                b[2] for b in self.buffer
            ])

            window_duration = (
                now - self.buffer[0][0]
            )

            if (
                present.mean() >= 0.5
                and window_duration >= WINDOW_SEC * 0.5
            ):

                self.predict(present)

            else:

                self.reset_prediction()

        frame = cv2.flip(frame, 1)

        return {
            "frame": frame,
            "label": self.translated_label(),
            "confidence": self.confidence,
            "margin": self.margin,
            "sentence": self.get_sentence(),
            "hand_present": hand_present
        }


    # ============== WORD SEGMENTATION ==============

    def process_word_frame(self, frame, feat, now):

        previous_state = self.segmenter.state

        sequence = self.segmenter.update(
            feat, now
        )

        status = self.segmenter.get_status()

        if (
            previous_state == "IDLE"
            and status["state"] == "RECORDING"
        ):
            self.reset_prediction()

        if sequence is not None:

            self.predict_complete_gesture(sequence)

        elif (
            previous_state == "RECORDING"
            and status["state"] == "RELEASE"
        ):

            self.reset_prediction()

            print("Gesture rejected: insufficient data")

        frame = cv2.flip(frame, 1)

        return {
            "frame": frame,
            "label": self.translated_label(),
            "confidence": self.confidence,
            "margin": self.margin,
            "sentence": self.get_sentence(),
            "hand_present": feat is not None,
            "gesture_state": status["state"]
        }


    def predict_complete_gesture(self, sequence):

        sequence = np.asarray(
            sequence,
            dtype=np.float32
        )

        if sequence.shape != (SEQ_LEN, CAM_DIM):

            self.reset_prediction()
            return

        if not np.isfinite(sequence).all():

            self.reset_prediction()
            return

        cam_tensor = torch.tensor(
            self.normalize(sequence[None]),
            dtype=torch.float32
        )

        glove_tensor = torch.zeros(
            (1, SEQ_LEN, GLOVE_DIM),
            dtype=torch.float32
        )

        with torch.inference_mode():

            logits = self.net(
                glove_tensor,
                cam_tensor
            )

            probabilities = torch.softmax(
                logits,
                dim=1
            )[0]

            values, indices = torch.topk(
                probabilities,
                k=min(3, self.n_classes)
            )

        self.confidence = float(values[0])

        self.margin = (
            self.confidence - float(values[1])
        )

        predicted = self.classes[int(indices[0])]

        status = self.segmenter.get_status()

        top_three = " | ".join(
            f"{self.display_word(self.classes[int(i)])}: {float(v):.2%}"
            for v, i in zip(values, indices)
        )
        print(f"[Top predictions] {top_three}")
        print(
            f"[Active settings] Threshold: {self.threshold:.2%} | "
            f"Margin: {self.margin:.2%} | "
            f"Required margin: {self.margin_threshold:.2%} | "
            f"End: {status['last_reason']}"
        )

        accepted = (
            self.confidence >= self.threshold
            and self.margin >= self.margin_threshold
            and predicted != "idle"
        )

        if not accepted:

            self.label = (
                "Gesture not recognized"
                if predicted == "idle"
                else f"Possible: {translate(self.display_word(predicted), self.speaker.language)} (uncertain)"
            )

            print(
                f"Uncertain gesture: {predicted} | "
                f"Confidence: {self.confidence:.2%}"
            )

            return

        self.label = predicted

        self.words.append(predicted)

        self.last_word = predicted

        self.last_accept_time = time.monotonic()

        spoken = self.display_word(predicted)

        print(
            f"Detected: {spoken} | "
            f"Confidence: {self.confidence:.2%} | "
            f"Margin: {self.margin:.2%} | "
            f"Duration: {status['last_duration']:.2f}s | "
            f"End: {status['last_reason']}"
        )

        if self.auto_speak:

            self.speaker.say(spoken)


    # ============== AI PREDICTION ==============

    def predict(self, present):

        cam = resample_with_gaps(
            np.array([
                b[1] for b in self.buffer
            ]),
            present,
            SEQ_LEN
        )

        cam_tensor = torch.tensor(
            self.normalize(cam[None])
        )

        glove_tensor = torch.zeros(
            (1, SEQ_LEN, GLOVE_DIM),
            dtype=torch.float32
        )

        with torch.inference_mode():

            logits = self.net(
                glove_tensor,
                cam_tensor
            )

            probabilities = torch.softmax(
                logits, dim=1
            )[0]

            values, indices = torch.topk(
                probabilities, k=2
            )

        self.confidence = float(values[0])

        second_confidence = float(values[1])

        self.margin = (
            self.confidence - second_confidence
        )

        predicted = self.classes[int(indices[0])]

        now = time.monotonic()

        # Filter 1: Confidence

        confidence_passed = (
            self.confidence >= self.threshold
        )

        # Filter 2: Prediction margin

        margin_passed = (
            self.margin >= self.margin_threshold
        )

        if not confidence_passed or not margin_passed:

            self.label = ""
            self.reset_stability()
            return

        # Ignore idle class if present

        if predicted == "idle":

            self.label = ""
            self.last_word = None
            self.reset_stability()
            return

        # Filter 3: Continuous prediction history

        if (
            self.last_prediction_time is not None
            and now - self.last_prediction_time > 1.0
        ):
            self.reset_stability()

        self.last_prediction_time = now

        if predicted != self.candidate_label:

            self.recent.clear()
            self.candidate_label = predicted
            self.candidate_since = now

        self.recent.append(predicted)

        # Filter 4: Consecutive matching predictions

        consistent = (
            len(self.recent)
            == self.required_predictions
            and len(set(self.recent)) == 1
        )

        # Filter 5: Time-based stability

        stable_time = (
            now - self.candidate_since
        )

        time_passed = (
            stable_time >= self.stable_duration
        )

        if not consistent or not time_passed:

            self.label = ""
            return

        # Display stable prediction

        self.label = predicted

        # Filter 6: Prevent repeated signs

        if predicted == self.last_word:
            return

        # Filter 7: Acceptance cooldown

        if now - self.last_accept_time < self.cooldown:
            return

        # Accept the sign

        self.words.append(predicted)

        self.last_word = predicted
        self.last_accept_time = now

        spoken = self.display_word(predicted)

        print(
            f"Detected: {spoken} | "
            f"Confidence: {self.confidence:.2%} | "
            f"Margin: {self.margin:.2%} | "
            f"Stable: {stable_time:.2f}s"
        )

        if self.auto_speak:
            self.speaker.say(spoken)

    # ============== SENTENCE CONTROLS ==============

    def get_raw_sentence(self):

        return raw_sentence(
            self.words,
            alphabet=self.is_alphabet
        )

    def get_sentence(self):

        return build_sentence(
            self.words,
            alphabet=self.is_alphabet
        )

    def speak_sentence(self):

        sentence = self.get_sentence()

        if sentence:
            if self.is_alphabet or self.speaker.language == "en":
                self.speaker.say(sentence)
            else:
                for word in self.words:
                    self.speaker.say(self.display_word(word))

    def delete_last(self):

        if self.segmenter is not None:
            self.segmenter.reset()

        if self.words:
            self.words.pop()

        self.buffer.clear()
        self.reset_prediction()

    def clear(self):

        if self.segmenter is not None:
            self.segmenter.reset()

        self.words.clear()
        self.buffer.clear()

        self.last_word = None
        self.no_hand_since = None
        self.last_accept_time = float("-inf")

        self.reset_prediction()

    def set_threshold(self, value):

        value = float(value)

        if not 0 <= value <= 1:
            raise ValueError("Invalid confidence threshold")

        if value != self.threshold:

            print(
                f"[Threshold] Changed: "
                f"{self.threshold:.1%} -> {value:.1%}",
                flush=True
            )
            self.threshold = value

            if self.segmenter is not None:
                self.segmenter.reset()

            self.buffer.clear()
            self.reset_prediction()

    def close(self):

        self.tracker.close()
