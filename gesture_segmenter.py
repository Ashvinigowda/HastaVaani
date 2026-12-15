
import numpy as np

from collections import deque
from config import SEQ_LEN, CAM_DIM
from features import resample_with_gaps


class GestureSegmenter:

    def __init__(
        self,
        min_duration=0.6,
        max_duration=5.0,
        end_pause=0.65,
        release_duration=0.4,
        motion_threshold=0.12,
        min_detection=0.50,
        pre_roll=0.25
    ):

        self.min_duration = min_duration
        self.max_duration = max_duration
        self.end_pause = end_pause
        self.release_duration = release_duration
        self.motion_threshold = motion_threshold
        self.min_detection = min_detection
        self.pre_roll = pre_roll

        self.reset()

    def reset(self):

        self.state = "IDLE"

        self.buffer = []
        self.history = deque()

        self.start_time = None
        self.last_motion_time = None
        self.last_seen_time = None

        self.previous_feature = None
        self.previous_time = None

        self.release_since = None

        self.motion = 0.0
        self.smoothed_motion = 0.0

        self.last_duration = 0.0
        self.last_quality = 0.0
        self.last_reason = ""

    # Calculate movement between frames

    def calculate_motion(self, feature, now):

        if feature is None:

            self.previous_feature = None
            self.previous_time = None

            return 0.0

        feature = np.asarray(
            feature,
            dtype=np.float32
        )

        if self.previous_feature is None:

            self.previous_feature = feature.copy()
            self.previous_time = now

            return 0.0

        dt = max(
            now - self.previous_time,
            0.001
        )

        previous = self.previous_feature

        scores = []

        # Each hand contains 66 features

        for offset in (0, 66):

            current_hand = feature[
                offset:offset + 66
            ]

            previous_hand = previous[
                offset:offset + 66
            ]

            current_present = np.any(
                current_hand != 0
            )

            previous_present = np.any(
                previous_hand != 0
            )

            if not (
                current_present
                and previous_present
            ):

                continue

            # Relative landmark movement

            current_shape = current_hand[:63]

            previous_shape = previous_hand[:63]

            shape_motion = np.mean(
                np.abs(
                    current_shape - previous_shape
                )
            ) / dt

            # Wrist movement

            wrist_motion = np.linalg.norm(
                current_hand[63:65]
                - previous_hand[63:65]
            ) / dt

            score = (
                0.5 * shape_motion
                + wrist_motion
            )

            scores.append(float(score))

        self.previous_feature = feature.copy()
        self.previous_time = now

        return max(scores, default=0.0)

    # Start recording a gesture

    def start_recording(self, now):

        self.state = "RECORDING"

        self.buffer = list(self.history)

        self.start_time = (
            self.buffer[0][0]
            if self.buffer
            else now
        )

        self.last_motion_time = now
        self.last_seen_time = now

    # Complete and validate the gesture

    def finish(self, reason):

        self.last_reason = reason

        self.state = "RELEASE"
        self.release_since = None

        if not self.buffer:

            return None

        # Remove leading and trailing missing frames

        valid = [
            i for i, item in enumerate(self.buffer)
            if item[2]
        ]

        if not valid:

            self.buffer.clear()
            return None

        captured = self.buffer[
            valid[0]:valid[-1] + 1
        ]

        self.buffer.clear()
        self.history.clear()

        duration = (
            captured[-1][0]
            - captured[0][0]
        )

        features = np.asarray(
            [item[1] for item in captured],
            dtype=np.float32
        )

        present = np.asarray(
            [item[2] for item in captured],
            dtype=bool
        )

        quality = float(present.mean())

        self.last_duration = duration
        self.last_quality = quality

        if duration < self.min_duration:

            return None

        if quality < self.min_detection:

            return None

        if present.sum() < 5:

            return None

        sequence = resample_with_gaps(
            features,
            present,
            SEQ_LEN
        )

        sequence = np.asarray(
            sequence,
            dtype=np.float32
        )

        if sequence.shape != (
            SEQ_LEN, CAM_DIM
        ):

            return None

        if not np.isfinite(sequence).all():

            return None

        return sequence

    # Process one incoming frame

    def update(self, feature, now):

        present = feature is not None

        self.motion = self.calculate_motion(
            feature,
            now
        )

        self.smoothed_motion = (
            0.65 * self.smoothed_motion
            + 0.35 * self.motion
        )

        moving = (
            present
            and self.smoothed_motion
            >= self.motion_threshold
        )

        if present:

            feature = np.asarray(
                feature,
                dtype=np.float32
            ).copy()

        else:

            feature = np.zeros(
                CAM_DIM,
                dtype=np.float32
            )

        item = (now, feature, present)

        # STATE 1: IDLE

        if self.state == "IDLE":

            self.history.append(item)

            while (
                self.history
                and now - self.history[0][0]
                > self.pre_roll
            ):

                self.history.popleft()

            # Hand appearance starts a candidate.
            # This also supports stationary signs.

            if present:

                self.start_recording(now)

            return None

        # STATE 2: RECORDING

        if self.state == "RECORDING":

            self.buffer.append(item)

            if present:

                self.last_seen_time = now

            if moving:

                self.last_motion_time = now

            duration = now - self.start_time

            # Prevent unlimited recording

            if duration >= self.max_duration:

                return self.finish(
                    "maximum_duration"
                )

            # Hand disappears for a sustained period

            if not present:

                missing_time = (
                    now - self.last_seen_time
                )

                if missing_time >= self.end_pause:

                    return self.finish(
                        "hand_disappeared"
                    )

                return None

            # Movement has stopped

            quiet_time = (
                now - self.last_motion_time
            )

            if (
                duration >= self.min_duration
                and quiet_time >= self.end_pause
            ):

                return self.finish(
                    "movement_stopped"
                )

            return None

        # STATE 3: RELEASE

        if self.state == "RELEASE":

            # Wait for a neutral interval before
            # recording another gesture.

            if not present:

                if self.release_since is None:

                    self.release_since = now

                if (
                    now - self.release_since
                    >= self.release_duration
                ):

                    self.state = "IDLE"
                    self.history.clear()

                    self.previous_feature = None
                    self.previous_time = None

                    self.smoothed_motion = 0.0

            else:

                self.release_since = None

            return None

        return None

    # Finish remaining gesture at end of a video

    def flush(self):

        if self.state == "RECORDING":

            return self.finish("end_of_stream")

        return None

    # Return diagnostic information

    def get_status(self):

        return {

            "state": self.state,

            "motion": self.motion,

            "smoothed_motion":
                self.smoothed_motion,

            "buffer_frames":
                len(self.buffer),

            "last_duration":
                self.last_duration,

            "last_quality":
                self.last_quality,

            "last_reason":
                self.last_reason
        }
