from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


root = Path(__file__).resolve().parents[1]
governance_dir = root / "outputs" / "governance"
risk_register_path = governance_dir / "risk_register.csv"

RISK_LEVELS = (
    (1, 4, "Low"),
    (5, 9, "Moderate"),
    (10, 16, "High"),
    (17, 25, "Critical"),
)

DEFAULT_RISKS: list[dict[str, Any]] = [
    {
        "risk_id": "R1",
        "risk": "Misinterpretation as real personality assessment",
        "category": "Use / misuse",
        "likelihood": 3,
        "impact": 5,
        "mitigation": "Disclaimers, prohibited-use list, and model card in the app.",
        "status": "Mitigated",
        "rmf_function": "GOVERN / MANAGE",
    },
    {
        "risk_id": "R2",
        "risk": "Poor generalization to unseen LLM sources",
        "category": "Performance",
        "likelihood": 4,
        "impact": 4,
        "mitigation": "LOSO eval across 10 sources; track per-source metrics.",
        "status": "Monitoring",
        "rmf_function": "MEASURE / MANAGE",
    },
    {
        "risk_id": "R3",
        "risk": "Incorrect intensity classification",
        "category": "Performance",
        "likelihood": 3,
        "impact": 3,
        "mitigation": "CORAL ordinal head; check confusion matrices for adjacent errors.",
        "status": "Mitigated",
        "rmf_function": "MEASURE / MANAGE",
    },
    {
        "risk_id": "R4",
        "risk": "Overconfidence in model outputs",
        "category": "Human factors",
        "likelihood": 3,
        "impact": 4,
        "mitigation": "Show probs only when the model returns them; flag low-confidence cases.",
        "status": "Mitigated",
        "rmf_function": "MAP / MANAGE",
    },
    {
        "risk_id": "R5",
        "risk": "Data leakage across train/val/test",
        "category": "Data integrity",
        "likelihood": 2,
        "impact": 5,
        "mitigation": "Identical descriptions share desc_group and stay in the same split.",
        "status": "Mitigated",
        "rmf_function": "MAP / MEASURE",
    },
]


def ensure_governance_dir() -> Path:
    governance_dir.mkdir(parents=True, exist_ok=True)
    return governance_dir


def risk_score(likelihood: int | float, impact: int | float) -> int:
    return int(likelihood) * int(impact)


def risk_level(score: int | float) -> str:
    value = int(score)
    for low, high, label in RISK_LEVELS:
        if low <= value <= high:
            return label
    return "Unknown"


def annotate_risks(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if "likelihood" not in out.columns or "impact" not in out.columns:
        return out
    out["likelihood"] = pd.to_numeric(out["likelihood"], errors="coerce").fillna(1).astype(int).clip(1, 5)
    out["impact"] = pd.to_numeric(out["impact"], errors="coerce").fillna(1).astype(int).clip(1, 5)
    out["risk_score"] = out["likelihood"] * out["impact"]
    out["risk_level"] = out["risk_score"].map(risk_level)
    return out


def default_risk_register() -> pd.DataFrame:
    return annotate_risks(pd.DataFrame(DEFAULT_RISKS))


def load_risk_register() -> pd.DataFrame:
    ensure_governance_dir()
    if not risk_register_path.exists():
        frame = default_risk_register()
        save_risk_register(frame)
        return frame
    try:
        frame = pd.read_csv(risk_register_path)
    except Exception:
        return default_risk_register()
    if frame.empty:
        return default_risk_register()
    return annotate_risks(frame)


def save_risk_register(frame: pd.DataFrame) -> Path:
    ensure_governance_dir()
    annotated = annotate_risks(frame)
    preferred = [
        "risk_id",
        "risk",
        "category",
        "likelihood",
        "impact",
        "risk_score",
        "risk_level",
        "mitigation",
        "status",
        "rmf_function",
    ]
    cols = [c for c in preferred if c in annotated.columns] + [
        c for c in annotated.columns if c not in preferred
    ]
    annotated[cols].to_csv(risk_register_path, index=False)
    return risk_register_path


def safe_read_csv(rel_or_path: str | Path) -> pd.DataFrame | None:
    path = root / rel_or_path if not Path(rel_or_path).is_absolute() else Path(rel_or_path)
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def safe_read_json(rel_or_path: str | Path) -> dict[str, Any] | None:
    path = root / rel_or_path if not Path(rel_or_path).is_absolute() else Path(rel_or_path)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def build_model_card() -> dict[str, Any]:
    split_meta = safe_read_json("outputs/splits/split_meta.json") or {}
    exp_cfg = safe_read_json("outputs/config/experiment_config.json") or {}
    demo = safe_read_json("outputs/config/demo_manifest.json") or {}
    trait = safe_read_csv("outputs/metrics/trait_classification_summary.csv")
    intensity = safe_read_csv("outputs/metrics/intensity_prediction_summary.csv")
    multitask = safe_read_csv("outputs/metrics/multitask_comparison_summary.csv")
    loso_agg = safe_read_csv("outputs/loso/loso_paper_summary.csv")

    random_split: dict[str, Any] = {}
    if trait is not None and not trait.empty:
        best = trait.sort_values("macro_f1", ascending=False).iloc[0]
        random_split["best_trait"] = {
            "representation": best.get("representation"),
            "model": best.get("model"),
            "macro_f1": float(best["macro_f1"]),
            "accuracy": float(best["accuracy"]) if "accuracy" in best else None,
        }
    if intensity is not None and not intensity.empty:
        best_i = intensity.sort_values("qwk", ascending=False).iloc[0]
        random_split["best_intensity"] = {
            "representation": best_i.get("representation"),
            "model": best_i.get("model"),
            "qwk": float(best_i["qwk"]),
            "mae": float(best_i["mae"]) if "mae" in best_i and pd.notna(best_i["mae"]) else None,
        }
    if multitask is not None and not multitask.empty:
        mt_trait = multitask[
            (multitask["setup"] == "shared_multitask") & (multitask["task"] == "trait")
        ]
        mt_int = multitask[
            (multitask["setup"] == "shared_multitask") & (multitask["task"] == "intensity")
        ]
        if not mt_trait.empty:
            random_split["multitask_trait_macro_f1"] = float(mt_trait.iloc[0]["macro_f1"])
        if not mt_int.empty and pd.notna(mt_int.iloc[0].get("qwk")):
            random_split["multitask_intensity_qwk"] = float(mt_int.iloc[0]["qwk"])

    loso: dict[str, Any] = {}
    if loso_agg is not None and not loso_agg.empty:
        row = loso_agg[
            (loso_agg["task"] == "trait")
            & (loso_agg["model"] == "logistic_regression")
            & (loso_agg["representation"] == "mpnet")
        ]
        if not row.empty:
            r = row.iloc[0]
            loso["mpnet_logreg_trait"] = {
                "macro_f1_mean": float(r["macro_f1_mean"]),
                "macro_f1_std": float(r["macro_f1_std"]),
            }
        row_i = loso_agg[
            (loso_agg["task"] == "intensity")
            & (loso_agg["model"] == "logistic_regression")
            & (loso_agg["representation"] == "mpnet")
        ]
        if not row_i.empty:
            r = row_i.iloc[0]
            loso["mpnet_logreg_intensity"] = {
                "qwk_mean": float(r["qwk_mean"]) if pd.notna(r.get("qwk_mean")) else None,
                "qwk_std": float(r["qwk_std"]) if pd.notna(r.get("qwk_std")) else None,
            }
        row_mt = loso_agg[
            (loso_agg["task"] == "trait")
            & (loso_agg["model"] == "shared_multitask")
            & (loso_agg["representation"] == "mpnet")
        ]
        if not row_mt.empty:
            r = row_mt.iloc[0]
            loso["mpnet_multitask_trait"] = {
                "macro_f1_mean": float(r["macro_f1_mean"]),
                "macro_f1_std": float(r["macro_f1_std"]),
            }

    embedding = demo.get("embedding_model") or exp_cfg.get("mpnet_model") or "sentence-transformers/all-mpnet-base-v2"

    return {
        "model_name": "Big Five semantic classifier",
        "embedding_model": embedding,
        "heads": {
            "trait": "MPNet + logistic regression (TF-IDF baseline also available)",
            "intensity": "MPNet + CORAL (multi-task MLP alternative)",
            "multitask": "shared MLP, trait + intensity heads",
        },
        "dataset": {
            "path": exp_cfg.get("dataset_path", "data/bigfive_dataset.csv"),
            "n_rows": split_meta.get("n_rows"),
            "sources": split_meta.get("sources", []),
            "traits": split_meta.get("trait_classes", []),
            "levels": split_meta.get("levels", []),
            "scope": "Synthetic personality descriptions from multiple LLM sources (not human assessments)",
        },
        "methodology": {
            "splits": split_meta.get("counts", {}),
            "split_ratios": split_meta.get("ratios") or exp_cfg.get("split_ratios"),
            "stratify": split_meta.get("stratify"),
            "leakage_control": exp_cfg.get("leakage_control"),
            "representations": exp_cfg.get("representations", ["tfidf", "mpnet"]),
            "random_seed": split_meta.get("random_seed") or exp_cfg.get("random_seed"),
        },
        "random_split_results": random_split,
        "loso_results": loso,
        "limitations": [
            "Trained on synthetic text, not clinical or survey instruments.",
            "Not for diagnosis, individual assessment, or consequential decisions.",
            "Scores can drop on held-out LLM sources (see LOSO).",
            "Intensity is harder than trait; adjacent-level errors are common.",
            "Confidence is shown only when the loaded model actually returns it.",
        ],
        "intended_use": "Research and coursework only. Classifies synthetic Big Five descriptions.",
        "artifacts_missing": {
            "trait_summary": trait is None,
            "intensity_summary": intensity is None,
            "multitask_summary": multitask is None,
            "loso_summary": loso_agg is None,
            "split_meta": not bool(split_meta),
            "experiment_config": not bool(exp_cfg),
        },
    }


def confidence_display_policy(mode: str) -> dict[str, Any]:
    if mode == "tfidf baseline":
        return {
            "trait_probs": True,
            "trait_confidence": True,
            "intensity_probs": False,
            "intensity_confidence": False,
            "intensity_prob_label": None,
            "intensity_conf_label": None,
            "notes": "TF-IDF + logistic regression: trait probabilities only.",
        }
    if mode == "multi-task":
        return {
            "trait_probs": True,
            "trait_confidence": True,
            "intensity_probs": True,
            "intensity_confidence": True,
            "intensity_prob_label": "Intensity level probabilities (softmax)",
            "intensity_conf_label": "Intensity confidence (max softmax)",
            "notes": "Multi-task softmax outputs. Not calibrated certainty.",
        }
    return {
        "trait_probs": True,
        "trait_confidence": True,
        "intensity_probs": True,
        "intensity_confidence": True,
        "intensity_prob_label": "CORAL threshold probabilities P(level > k)",
        "intensity_conf_label": "Ordinal threshold agreement (derived)",
        "notes": "Trait: logistic predict_proba. Intensity: CORAL thresholds (not class probabilities).",
    }


def uncertainty_assessment(result: dict[str, Any]) -> dict[str, Any]:
    flags: list[str] = []
    trait_conf = result.get("trait_confidence")
    trait_probs = result.get("trait_probs") or {}

    if trait_conf is not None and trait_conf < 0.55:
        flags.append(f"Trait confidence is low ({trait_conf:.1%}).")

    if isinstance(trait_probs, dict) and len(trait_probs) >= 2:
        ranked = sorted(trait_probs.values(), reverse=True)
        gap = float(ranked[0] - ranked[1])
        if gap < 0.12:
            flags.append(f"Top trait probabilities are close (gap {gap:.1%}).")

    intensity_conf = result.get("intensity_confidence")
    mode = result.get("mode")
    if intensity_conf is not None and result.get("intensity") is not None:
        threshold = 0.55 if mode == "multi-task" else 0.60
        if intensity_conf < threshold:
            label = "Intensity confidence" if mode == "multi-task" else "Ordinal threshold agreement"
            flags.append(f"{label} is low ({intensity_conf:.1%}).")

    return {
        "has_warning": bool(flags),
        "flags": flags,
        "supported": trait_conf is not None or intensity_conf is not None,
    }


def model_version_label(mode: str, embedding_model: str | None = None) -> str:
    emb = embedding_model or "sentence-transformers/all-mpnet-base-v2"
    short = emb.split("/")[-1]
    mode_key = {
        "mpnet + coral": "mpnet_coral",
        "multi-task": "multitask",
        "tfidf baseline": "tfidf_logreg",
    }.get(mode, mode.replace(" ", "_"))
    return f"{short}__{mode_key}"
