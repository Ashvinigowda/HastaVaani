
from pathlib import Path
import ast

path = Path("recognition_engine.py")

source = path.read_text(encoding="utf-8-sig")

if "from gesture_segmenter import GestureSegmenter" in source:
    raise SystemExit("Gesture segmenter already integrated.")


def replace_once(old, new):

    global source

    if source.count(old) != 1:
        raise RuntimeError(
            f"Expected exactly one match: {old[:80]}"
        )

    source = source.replace(old, new, 1)


# 1. Import the gesture segmenter

replace_once(
    "from camera import HandTracker",
    "from camera import HandTracker\n"
    "from gesture_segmenter import GestureSegmenter"
)


# 2. Initialize segmentation for word mode only

replace_once(
    "        self.load_calibration()",
    """        self.load_calibration()

        self.segmenter = (
            None if self.is_alphabet
            else GestureSegmenter()
        )"""
)


# 3. Route word recognition to the new pipeline

replace_once(
    "        hand_present = feat is not None",
    """        hand_present = feat is not None

        if not self.is_alphabet:
            return self.process_word_frame(
                frame, feat, now
            )"""
)


# 4. Add complete gesture recognition

new_methods = '''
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
            "label": (
                self.display_word(self.label)
                if self.label else ""
            ),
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
                k=2
            )

        self.confidence = float(values[0])

        self.margin = (
            self.confidence - float(values[1])
        )

        predicted = self.classes[int(indices[0])]

        status = self.segmenter.get_status()

        accepted = (
            self.confidence >= self.threshold
            and self.margin >= self.margin_threshold
            and predicted != "idle"
        )

        if not accepted:

            self.label = ""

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

'''

replace_once(
    "    # ============== AI PREDICTION ==============",
    new_methods
    + "\n    # ============== AI PREDICTION =============="
)


# 5. Reset segmentation when deleting a word

replace_once(
    """    def delete_last(self):

        if self.words:""",
    """    def delete_last(self):

        if self.segmenter is not None:
            self.segmenter.reset()

        if self.words:"""
)


# 6. Reset segmentation when clearing the sentence

replace_once(
    """    def clear(self):

        self.words.clear()""",
    """    def clear(self):

        if self.segmenter is not None:
            self.segmenter.reset()

        self.words.clear()"""
)


# 7. Reset segmentation when changing threshold

replace_once(
    """            self.threshold = value

            self.buffer.clear()""",
    """            self.threshold = value

            if self.segmenter is not None:
                self.segmenter.reset()

            self.buffer.clear()"""
)


# 8. Verify syntax before saving

ast.parse(source)

path.write_text(
    source,
    encoding="utf-8"
)

print("=" * 55)
print("RECOGNITION ENGINE UPDATED SUCCESSFULLY")
print("=" * 55)

print("Alphabet recognition: Preserved")
print("Word segmentation: Integrated")
print("Confidence filtering: Preserved")
print("Sentence formation: Preserved")
print("Text-to-speech: Preserved")
print("Model weights: Unchanged")
print("Python syntax: Valid")
