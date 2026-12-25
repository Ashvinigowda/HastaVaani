import sys
import json
import time
import numpy as np
import torch

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEPLOYMENT = ROOT / "deployment_v4"

sys.path.insert(0, str(DEPLOYMENT / "code"))

from models_v4 import BiGRUAttention


class InferenceV4:

    def __init__(self):

        torch.set_num_threads(2)

        self.device = torch.device("cpu")

        with open(
            DEPLOYMENT / "metadata/v4_classes.json"
        ) as f:
            self.classes = json.load(f)

        with open(
            DEPLOYMENT / "metadata/v4_config.json"
        ) as f:
            self.config = json.load(f)

        self.threshold = self.config[
            "confidence_threshold"
        ]

        checkpoint = torch.load(
            DEPLOYMENT / "models/bigru_v4_best.pt",
            map_location="cpu",
            weights_only=True
        )

        self.mean = checkpoint["mean"].numpy()
        self.std = checkpoint["std"].numpy()

        assert len(self.classes) == 141
        assert self.mean.shape == (308,)
        assert self.std.shape == (308,)
        assert np.all(self.std > 0)

        self.model = BiGRUAttention()

        self.model.load_state_dict(
            checkpoint["state"],
            strict=True
        )

        self.model.to(self.device)
        self.model.eval()

        print("HastaVaani V4 model loaded")
        print("Classes:", len(self.classes))
        print("Threshold:", self.threshold)

    def normalize(self, features):

        x = np.asarray(
            features, dtype=np.float32
        ).copy()

        if x.ndim != 2 or x.shape[1] != 308:
            raise ValueError(
                "Expected shape (frames, 308)"
            )

        if len(x) == 0:
            raise ValueError("Empty sequence")

        if not np.isfinite(x).all():
            raise ValueError("Invalid features")

        left = x[:, 305] > 0.5
        right = x[:, 306] > 0.5
        face = x[:, 307] > 0.5

        groups = [
            (0, 112, left),
            (112, 121, left & face),
            (121, 233, right),
            (233, 242, right & face),
            (242, 302, face),
            (302, 305, left & right)
        ]

        for start, end, valid in groups:

            block = (
                x[:, start:end]
                - self.mean[start:end]
            ) / self.std[start:end]

            block[~valid] = 0

            x[:, start:end] = block

        return x

    @torch.inference_mode()
    def predict(self, features):

        start = time.perf_counter()

        x = self.normalize(features)

        if not np.any(x[:, 305:307] > 0.5):

            return {
                "label": None,
                "confidence": 0.0,
                "accepted": False,
                "top3": [],
                "reason": "No hands detected",
                "latency_ms": (
                    time.perf_counter() - start
                ) * 1000
            }

        tensor = torch.from_numpy(x).unsqueeze(0)

        lengths = torch.tensor(
            [len(x)], dtype=torch.long
        )

        logits = self.model(tensor, lengths)

        probabilities = torch.softmax(
            logits, dim=1
        )[0]

        scores, indices = torch.topk(
            probabilities, k=3
        )

        top3 = [
            {
                "label": self.classes[int(index)],
                "confidence": float(score)
            }
            for score, index in zip(scores, indices)
        ]

        confidence = top3[0]["confidence"]

        accepted = confidence >= self.threshold

        return {
            "label": top3[0]["label"],
            "confidence": confidence,
            "accepted": accepted,
            "top3": top3,
            "latency_ms": (
                time.perf_counter() - start
            ) * 1000
        }
