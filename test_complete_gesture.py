
import cv2
import numpy as np
import torch
import time

from camera import HandTracker
from features import resample_with_gaps
from models import SignNet
from config import SEQ_LEN, GLOVE_DIM, CAM_DIM

MODEL_PATH = "models/camera_words_v3.pt"

# Load trained model
ck = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=False
)

classes = ck["classes"]

model = SignNet(
    mode="camera",
    n_classes=len(classes)
)

model.load_state_dict(ck["state"])
model.eval()

cm = np.asarray(ck["cm"], dtype=np.float32)
cs = np.asarray(ck["cs"], dtype=np.float32)

tracker = HandTracker()

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    tracker.close()
    raise RuntimeError("Cannot open webcam")

recording = False
frames = []
present = []
predictions = []
start_time = 0
status = "Press SPACE to start"


def predict_gesture(frames, present):

    if len(frames) < 12:
        return [], "Recording too short"

    detection_rate = np.mean(present)

    if detection_rate < 0.5:
        return [], "Insufficient hand detection"

    cam = resample_with_gaps(
        np.asarray(frames),
        np.asarray(present),
        SEQ_LEN
    )

    cam = cam[None]

    mask = np.any(
        cam != 0,
        axis=-1,
        keepdims=True
    )

    cam = np.where(
        mask,
        (cam - cm) / np.maximum(cs, 1e-6),
        0
    ).astype(np.float32)

    cam_tensor = torch.from_numpy(cam)

    glove_tensor = torch.zeros(
        (1, SEQ_LEN, GLOVE_DIM),
        dtype=torch.float32
    )

    with torch.inference_mode():

        logits = model(
            glove_tensor,
            cam_tensor
        )

        probabilities = torch.softmax(
            logits, dim=1
        )[0]

        values, indices = torch.topk(
            probabilities, k=5
        )

    output = []

    for value, index in zip(values, indices):

        label = classes[int(index)]
        confidence = float(value)

        output.append(
            (label, confidence)
        )

    return output, "Prediction completed"


print("Model loaded successfully")
print("Total classes:", len(classes))
print("SPACE: Start / Finish gesture")
print("C: Clear")
print("Q: Quit")

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        feat, results = tracker.process(frame)
        tracker.draw(frame, results)

        if recording:

            hand_present = feat is not None

            frames.append(
                feat.copy() if hand_present
                else np.zeros(CAM_DIM, np.float32)
            )

            present.append(hand_present)

        frame = cv2.flip(frame, 1)

        cv2.rectangle(
            frame,
            (0, 0),
            (640, 100),
            (25, 25, 25),
            -1
        )

        if recording:

            elapsed = time.monotonic() - start_time

            cv2.putText(
                frame,
                f"RECORDING: {elapsed:.1f}s",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

            cv2.putText(
                frame,
                f"Captured frames: {len(frames)}",
                (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

        else:

            cv2.putText(
                frame,
                status,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2
            )

        if predictions and not recording:

            cv2.rectangle(
                frame,
                (0, 105),
                (340, 310),
                (25, 25, 25),
                -1
            )

            for i, (label, confidence) in enumerate(
                predictions
            ):

                text = (
                    f"{i + 1}. "
                    f"{label.replace('_', ' ')}: "
                    f"{confidence:.1%}"
                )

                color = (
                    (0, 255, 0) if i == 0
                    else (255, 255, 255)
                )

                cv2.putText(
                    frame,
                    text,
                    (10, 135 + i * 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    color,
                    2
                )

        cv2.imshow(
            "HastaVaani - Complete Gesture Test",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("c"):

            recording = False
            frames.clear()
            present.clear()
            predictions.clear()
            status = "Press SPACE to start"

        elif key == 32:

            if not recording:

                frames = []
                present = []
                predictions = []

                recording = True
                start_time = time.monotonic()

                print("\nRecording started...")

            else:

                recording = False

                duration = (
                    time.monotonic() - start_time
                )

                predictions, status = predict_gesture(
                    frames, present
                )

                print("\n===== GESTURE RESULTS =====")
                print(f"Duration: {duration:.2f}s")
                print("Total frames:", len(frames))

                if present:
                    print(
                        f"Hand detection: "
                        f"{np.mean(present):.2%}"
                    )

                print(status)

                for i, (label, confidence) in enumerate(
                    predictions
                ):

                    print(
                        f"{i + 1}. {label}: "
                        f"{confidence:.2%}"
                    )

                if predictions:
                    if predictions[0][1] >= 0.80:
                        print("High-confidence prediction")
                    else:
                        print("Uncertain prediction")

finally:

    cap.release()
    tracker.close()
    cv2.destroyAllWindows()
