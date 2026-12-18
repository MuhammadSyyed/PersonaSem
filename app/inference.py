from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
import torch.nn as nn
from sentence_transformers import SentenceTransformer


root = Path(__file__).resolve().parents[1]
artifacts = root / "artifacts"


class coralhead(nn.Module):
    def __init__(self, in_dim: int = 768, hidden: int = 256, n_classes: int = 5, dropout: float = 0.2):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.coral = nn.Linear(hidden // 2, n_classes - 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.coral(self.backbone(x))


class multitaskmlp(nn.Module):
    def __init__(
        self,
        in_dim: int = 768,
        hidden: int = 256,
        n_traits: int = 5,
        n_levels: int = 5,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.trait_head = nn.Linear(hidden // 2, n_traits)
        self.intensity_head = nn.Linear(hidden // 2, n_levels)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.shared(x)
        return self.trait_head(z), self.intensity_head(z)


def coral_logits_to_levels(logits: torch.Tensor) -> np.ndarray:
    probs = torch.sigmoid(logits)
    return (probs > 0.5).sum(dim=1).cpu().numpy().astype(int) + 1


def load_encoder(model_name: str = "sentence-transformers/all-mpnet-base-v2") -> SentenceTransformer:
    return SentenceTransformer(model_name)


def load_bundle() -> dict[str, Any]:
    label_meta = joblib.load(artifacts / "meta" / "label_encoders.joblib")
    trait_classes = list(label_meta["trait_classes"])
    levels = list(label_meta["levels"])

    tfidf = joblib.load(artifacts / "tfidf" / "tfidf_vectorizer.joblib")
    trait_tfidf = joblib.load(artifacts / "trait" / "tfidf_logistic_regression.joblib")["model"]
    trait_mpnet = joblib.load(artifacts / "trait" / "mpnet_logistic_regression.joblib")["model"]
    intensity_mpnet = joblib.load(artifacts / "intensity" / "mpnet_logistic_regression.joblib")["model"]

    coral = coralhead()
    coral_ckpt = torch.load(artifacts / "coral" / "mpnet_coral.pt", map_location="cpu", weights_only=False)
    coral.load_state_dict(coral_ckpt["state_dict"])
    coral.eval()

    multitask = multitaskmlp()
    mt_ckpt = torch.load(artifacts / "multitask" / "shared_multitask.pt", map_location="cpu", weights_only=False)
    multitask.load_state_dict(mt_ckpt["state_dict"])
    multitask.eval()

    return {
        "trait_classes": trait_classes,
        "levels": levels,
        "tfidf": tfidf,
        "trait_tfidf": trait_tfidf,
        "trait_mpnet": trait_mpnet,
        "intensity_mpnet": intensity_mpnet,
        "coral": coral,
        "multitask": multitask,
        "embedding_model": "sentence-transformers/all-mpnet-base-v2",
    }


def encode_text(encoder: SentenceTransformer, text: str) -> np.ndarray:
    emb = encoder.encode([text], convert_to_numpy=True, normalize_embeddings=False)
    return np.asarray(emb, dtype=np.float32)


def predict_personality(
    text: str,
    mode: str,
    bundle: dict[str, Any],
    encoder: SentenceTransformer | None,
) -> dict[str, Any]:
    clean = text.strip()
    if not clean:
        raise ValueError("description is empty")

    trait_classes = bundle["trait_classes"]

    if mode == "tfidf baseline":
        x = bundle["tfidf"].transform([clean])
        trait_model = bundle["trait_tfidf"]
        trait_probs = trait_model.predict_proba(x)[0]
        trait_idx = int(np.argmax(trait_probs))
        trait = trait_classes[trait_idx]
        trait_conf = float(trait_probs[trait_idx])
        intensity = None
        intensity_conf = None
        intensity_probs = None
        detail = "tf-idf + logistic regression (trait only)"
    elif mode == "multi-task":
        assert encoder is not None
        x = encode_text(encoder, clean)
        xt = torch.tensor(x, dtype=torch.float32)
        with torch.no_grad():
            trait_logits, intensity_logits = bundle["multitask"](xt)
            trait_probs_t = torch.softmax(trait_logits, dim=1)[0].numpy()
            intensity_probs_t = torch.softmax(intensity_logits, dim=1)[0].numpy()
        trait_idx = int(np.argmax(trait_probs_t))
        intensity_idx = int(np.argmax(intensity_probs_t))
        trait = trait_classes[trait_idx]
        trait_conf = float(trait_probs_t[trait_idx])
        intensity = int(bundle["levels"][intensity_idx])
        intensity_conf = float(intensity_probs_t[intensity_idx])
        trait_probs = trait_probs_t
        intensity_probs = intensity_probs_t
        detail = "shared multi-task mlp on mpnet"
    else:
        assert encoder is not None
        x = encode_text(encoder, clean)
        trait_model = bundle["trait_mpnet"]
        trait_probs = trait_model.predict_proba(x)[0]
        trait_idx = int(np.argmax(trait_probs))
        trait = trait_classes[trait_idx]
        trait_conf = float(trait_probs[trait_idx])

        xt = torch.tensor(x, dtype=torch.float32)
        with torch.no_grad():
            coral_logits = bundle["coral"](xt)
            coral_probs = torch.sigmoid(coral_logits)[0].numpy()
        intensity = int(coral_logits_to_levels(coral_logits)[0])
        thresholds = np.arange(1, 5)
        intensity_conf = float(
            np.mean(np.where(thresholds < intensity, coral_probs, 1.0 - coral_probs))
        )
        intensity_probs = coral_probs
        detail = "mpnet logistic regression + coral ordinal head"

    return {
        "trait": trait,
        "trait_confidence": trait_conf,
        "trait_probs": {c: float(p) for c, p in zip(trait_classes, trait_probs)},
        "intensity": intensity,
        "intensity_confidence": intensity_conf,
        "intensity_probs": intensity_probs,
        "detail": detail,
        "mode": mode,
    }
