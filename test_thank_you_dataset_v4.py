
import cv2
import numpy as np
from pathlib import Path

from inference_v4 import InferenceV4
from test_custom_gesture_v4 import analyze

ROOT = Path(
    "../include_extracted/Greetings_2of2/"
    "Greetings/55. Thank you"
)

VIDEOS = [
    "MVI_9986.MOV",
    "MVI_0058.MOV",
    "MVI_0008.MOV"
]


def main():

    engine = InferenceV4()

    for name in VIDEOS:

        path = ROOT / name

        print("\n" + "=" * 60)
        print("VIDEO:", name)
        print("=" * 60)

        cap = cv2.VideoCapture(str(path))

        if not cap.isOpened():
            print("Cannot open video")
            cap.release()
            continue

        fps = cap.get(cv2.CAP_PROP_FPS)

        if not np.isfinite(fps) or fps <= 0:
            fps = 25.0

        recorded = []
        frame_index = 0
        last_bucket = -1

        try:
            while True:

                success, frame = cap.read()

                if not success:
                    break

                timestamp = frame_index / fps
                frame_index += 1

                bucket = int(timestamp * 20)

                if bucket <= last_bucket:
                    continue

                last_bucket = bucket

                recorded.append(
                    (timestamp, frame)
                )

        finally:
            cap.release()

        print("Source FPS:", fps)
        print("Sampled frames:", len(recorded))

        analyze(recorded, engine)

        recorded.clear()

    print("\nDATASET TEST COMPLETED")


if __name__ == "__main__":
    main()
