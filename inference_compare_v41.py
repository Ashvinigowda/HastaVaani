
import sys
import json
import time
import numpy as np
import torch
import torch.nn as nn

from pathlib import Path
from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence
)

ROOT = Path(__file__).resolve().parent

V4 = ROOT / "deployment_v4"
V41 = ROOT / "deployment_v41"

sys.path.insert(0, str(V4 / "code"))
sys.path.insert(0, str(V41 / "code"))

from models_v4 import BiGRUAttention as OriginalBiGRU
from augmentation_v41 import normalize_sequence


# ==========================================
# AUGMENTED MODEL ARCHITECTURE
# ==========================================

class AugmentedBiGRU(nn.Module):

    def __init__(self, feature_dim, n_classes):

        super().__init__()

        self.projection = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.2)
        )

        self.gru = nn.GRU(
            input_size=128,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2
        )

        self.attention = nn.Sequential(
            nn.Linear(256, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, n_classes)
        )

    def forward(self, x, lengths):

        x = self.projection(x)

        packed = pack_padded_sequence(
            x,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        packed_out, _ = self.gru(packed)

        out, _ = pad_packed_sequence(
            packed_out,
            batch_first=True
        )

        mask = (
            torch.arange(
                out.size(1),
                device=out.device
            )[None, :]
            < lengths.to(out.device)[:, None]
        )

        scores = self.attention(out).squeeze(-1)

        scores = scores.masked_fill(
            ~mask,
            float("-inf")
        )

        weights = torch.softmax(scores, dim=1)

        pooled = (
            out * weights.unsqueeze(-1)
        ).sum(dim=1)

        return self.classifier(pooled)


# ==========================================
# COMPARATIVE INFERENCE ENGINE
# ==========================================

class ComparativeInferenceV41:

    def __init__(self):

        torch.set_num_threads(2)

        self.device = torch.device("cpu")
        self.threshold = 0.92

        self.models = {}

        with open(V4 / "metadata/v4_classes.json") as f:
            classes_v4 = json.load(f)

        with open(V41 / "metadata/v41_classes.json") as f:
            classes_v41 = json.load(f)

        assert classes_v4 == classes_v41, \
            "Class ordering mismatch!"

        self.classes = classes_v41

        with np.load(
            V41 / "metadata/v41_normalization.npz"
        ) as stats:

            self.mean = stats["mean"].copy()
            self.std = stats["std"].copy()

        configurations = {
            "V4 Original": (
                V4 / "models/bigru_v4_best.pt",
                308
            ),
            "V4 Augmented": (
                V41 / "models/bigru_v4_augmented_best.pt",
                308
            ),
            "V4.1 Augmented": (
                V41 / "models/bigru_v41_augmented_best.pt",
                334
            )
        }

        for name, (path, dim) in configurations.items():

            self.load_model(name, path, dim)

        print("\nALL THREE MODELS LOADED SUCCESSFULLY")


    def load_model(self, name, path, dim):

        print("\nLoading:", name)

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

        assert checkpoint["feature_dim"] == dim

        assert checkpoint["n_classes"] == len(self.classes)

        if "classes" in checkpoint:

            assert list(checkpoint["classes"]) == self.classes

        # Select the correct model architecture

        if name == "V4 Original":

            model = OriginalBiGRU()

        else:

            model = AugmentedBiGRU(
                feature_dim=dim,
                n_classes=len(self.classes)
            )

        model = model.to(self.device)

        model.load_state_dict(
            checkpoint["state"],
            strict=True
        )

        model.eval()

        mean = self.mean.copy()
        std = self.std.copy()

        mean[:dim] = checkpoint["mean"].numpy()
        std[:dim] = checkpoint["std"].numpy()

        std = np.maximum(std, 1e-3)

        self.models[name] = {
            "model": model,
            "dim": dim,
            "mean": mean,
            "std": std
        }

        parameters = sum(
            p.numel() for p in model.parameters()
        )

        print("Features:", dim)
        print("Parameters:", parameters)
        print("Classes:", len(self.classes))
        print("Status: READY")


    def predict_model(self, name, features):

        info = self.models[name]

        features = np.asarray(
            features,
            dtype=np.float32
        )

        if (
            features.ndim != 2
            or features.shape[1] != 334
            or len(features) == 0
        ):

            raise ValueError(
                "Expected non-empty features with shape (T, 334)"
            )

        if not np.isfinite(features).all():

            raise ValueError(
                "Non-finite features detected"
            )

        hand_present = (
            (features[:, 305] > 0.5)
            | (features[:, 306] > 0.5)
        )

        if not hand_present.any():

            return {
                "label": None,
                "confidence": 0.0,
                "accepted": False,
                "top3": [],
                "latency_ms": 0.0,
                "reason": "No hands detected"
            }

        start = time.perf_counter()

        normalized = normalize_sequence(
            features,
            info["mean"],
            info["std"]
        )[:, :info["dim"]]

        tensor = torch.from_numpy(
            np.ascontiguousarray(normalized)
        ).unsqueeze(0).to(self.device)

        lengths = torch.tensor(
            [len(normalized)],
            dtype=torch.long
        )

        with torch.inference_mode():

            logits = info["model"](
                tensor,
                lengths
            )

            probabilities = torch.softmax(
                logits,
                dim=1
            )[0]

            values, indices = probabilities.topk(3)

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        top3 = [
            {
                "label": self.classes[idx.item()],
                "confidence": float(value.item())
            }
            for value, idx in zip(values, indices)
        ]

        return {
            "label": top3[0]["label"],
            "confidence": top3[0]["confidence"],
            "accepted": (
                top3[0]["confidence"] >= self.threshold
            ),
            "top3": top3,
            "latency_ms": elapsed
        }


    def predict_all(self, features):

        return {
            name: self.predict_model(name, features)
            for name in self.models
        }


# ==========================================
# INITIALIZATION TEST
# ==========================================

if __name__ == "__main__":

    engine = ComparativeInferenceV41()

    print("\nInference engine initialized.")
