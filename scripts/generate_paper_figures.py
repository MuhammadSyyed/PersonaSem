"""Generate compact single-column figures for the 6-page IEEE revision."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper_figures" / "6page"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    }
)

COLORS = {
    "lr": "#4C78A8",
    "svm": "#59A14F",
    "xgb": "#E15759",
    "coral": "#B07AA1",
    "indep": "#4C78A8",
    "mtl": "#E15759",
    "tfidf": "#4C78A8",
    "mpnet": "#59A14F",
    "mpnet_mtl": "#E15759",
}


def _save(fig: plt.Figure, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote {name}")


def _annotate_bars(ax, bars, fmt="{:.3f}", offset=0.01, fontsize=6.5, color="black"):
    ymax = ax.get_ylim()[1]
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            min(h + offset * (ymax - ax.get_ylim()[0]), ymax * 0.98),
            fmt.format(h),
            ha="center",
            va="bottom",
            fontsize=fontsize,
            color=color,
            clip_on=False,
        )


def fig_system_vertical() -> None:
    fig, ax = plt.subplots(figsize=(3.35, 4.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 14)
    ax.axis("off")

    boxes = [
        (11.8, "Multi-source Big Five corpus\nN=1,250 · 10 LLM sources"),
        (9.8, "Group-aware preprocessing &\nstratified splits (no leakage)"),
        (7.8, "TF-IDF (1–2 grams)  |  SBERT\nall-mpnet-base-v2 (768-d)"),
        (5.8, "Trait: LR / Linear SVM / XGB\nIntensity: classifiers + CORAL-style"),
        (3.8, "Shared multi-task MLP\n(joint trait + intensity)"),
        (1.8, "Eval: group test split + LOSO\nAcc / macro-F1 / MAE / QWK"),
    ]

    for y, text in boxes:
        patch = FancyBboxPatch(
            (0.6, y - 0.75),
            8.8,
            1.5,
            boxstyle="round,pad=0.08,rounding_size=0.15",
            linewidth=1.1,
            edgecolor="#222222",
            facecolor="#F2F2F2",
        )
        ax.add_patch(patch)
        ax.text(5, y, text, ha="center", va="center", fontsize=7.5)

    for y0, y1 in [(11.05, 10.55), (9.05, 8.55), (7.05, 6.55), (5.05, 4.55), (3.05, 2.55)]:
        ax.annotate(
            "",
            xy=(5, y1),
            xytext=(5, y0),
            arrowprops=dict(arrowstyle="->", color="#222222", lw=1.2),
        )

    ax.set_title("Cross-source pipeline", fontsize=8, pad=4)
    _save(fig, "fig01_system_vertical")


def fig_trait_macro_f1() -> None:
    reps = ["MPNet", "TF-IDF"]
    models = ["Log. Reg.", "Linear SVM", "XGBoost"]
    values = {
        "Log. Reg.": [0.979, 0.963],
        "Linear SVM": [0.979, 0.963],
        "XGBoost": [0.963, 0.889],
    }
    colors = [COLORS["lr"], COLORS["svm"], COLORS["xgb"]]

    fig, ax = plt.subplots(figsize=(3.35, 2.55))
    x = np.arange(len(reps))
    width = 0.25
    for i, (model, color) in enumerate(zip(models, colors)):
        bars = ax.bar(
            x + (i - 1) * width,
            values[model],
            width,
            label=model,
            color=color,
            edgecolor="black",
            linewidth=0.6,
        )
        _annotate_bars(ax, bars, offset=0.004, fontsize=6)

    ax.set_ylabel("Macro-$F_1$")
    ax.set_xticks(x)
    ax.set_xticklabels(reps)
    ax.set_ylim(0.86, 1.02)
    ax.axhline(0.90, color="#bbbbbb", lw=0.6, zorder=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=3, frameon=False, columnspacing=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    _save(fig, "fig02_trait_macro_f1")


def fig_intensity_coral() -> None:
    """Compact 2x2 CORAL vs conventional on MPNet (scores on bars)."""
    models = ["Log. Reg.", "Lin. SVM", "XGBoost", "CORAL"]
    metrics = {
        "Accuracy": [0.677, 0.714, 0.661, 0.746],
        "Macro-$F_1$": [0.674, 0.713, 0.660, 0.747],
        "MAE (lower better)": [0.439, 0.392, 0.444, 0.270],
        "QWK": [0.802, 0.826, 0.800, 0.922],
    }
    colors = [COLORS["lr"], COLORS["svm"], COLORS["xgb"], COLORS["coral"]]
    ylims = {
        "Accuracy": (0.55, 0.82),
        "Macro-$F_1$": (0.55, 0.82),
        "MAE (lower better)": (0.15, 0.52),
        "QWK": (0.70, 1.00),
    }

    fig, axes = plt.subplots(2, 2, figsize=(3.35, 3.35))
    for ax, (metric, vals) in zip(axes.ravel(), metrics.items()):
        bars = ax.bar(
            np.arange(len(models)),
            vals,
            color=colors,
            edgecolor="black",
            linewidth=0.6,
            width=0.72,
        )
        _annotate_bars(ax, bars, offset=0.008, fontsize=5.8)
        ax.set_title(metric, fontsize=7.5, pad=2)
        ax.set_xticks(np.arange(len(models)))
        ax.set_xticklabels(models, rotation=25, ha="right", fontsize=6)
        ax.set_ylim(*ylims[metric])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="y", labelsize=6)

    # Shared legend above
    from matplotlib.patches import Patch

    handles = [
        Patch(facecolor=c, edgecolor="black", label=m)
        for c, m in zip(colors, ["Log. Reg.", "Linear SVM", "XGBoost", "CORAL-style"])
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=False,
        fontsize=6.5,
        columnspacing=0.9,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    _save(fig, "fig03_mpnet_vs_coral")


def fig_confusion_pair() -> None:
    trait_cm = np.array(
        [
            [37, 0, 0, 0, 0],
            [0, 37, 0, 0, 0],
            [2, 0, 36, 0, 0],
            [0, 0, 0, 38, 0],
            [0, 1, 0, 1, 37],
        ]
    )
    coral_cm = np.array(
        [
            [30, 7, 1, 0, 0],
            [3, 25, 10, 1, 0],
            [0, 5, 28, 2, 1],
            [0, 0, 1, 31, 7],
            [0, 0, 0, 10, 27],
        ]
    )
    trait_labels = ["Agr.", "Con.", "Ext.", "Neu.", "Ope."]
    int_labels = ["1", "2", "3", "4", "5"]

    fig, axes = plt.subplots(2, 1, figsize=(3.2, 5.0))
    for ax, cm, labels, title, cmap, xlabel, ylabel in [
        (
            axes[0],
            trait_cm,
            trait_labels,
            "Trait (MPNet Log. Reg.)",
            "Blues",
            "Predicted trait",
            "True trait",
        ),
        (
            axes[1],
            coral_cm,
            int_labels,
            "Intensity (MPNet CORAL-style)",
            "Greens",
            "Predicted intensity",
            "True intensity",
        ),
    ]:
        im = ax.imshow(cm, cmap=cmap)
        ax.set_xticks(range(5))
        ax.set_yticks(range(5))
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_xlabel(xlabel, fontsize=7)
        ax.set_ylabel(ylabel, fontsize=7)
        ax.set_title(title, fontsize=8, pad=3)
        for i in range(5):
            for j in range(5):
                val = cm[i, j]
                ax.text(
                    j,
                    i,
                    str(val),
                    ha="center",
                    va="center",
                    color="white" if val >= cm.max() * 0.55 else "black",
                    fontsize=7,
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    _save(fig, "fig04_confusion_pair")


def fig_mtl() -> None:
    fig, axes = plt.subplots(2, 1, figsize=(3.2, 3.0), sharex=False)
    setups = ["Indep.", "Shared MTL"]
    trait = [0.979, 0.984]
    qwk = [0.835, 0.877]
    colors = [COLORS["indep"], COLORS["mtl"]]

    for ax, vals, ylabel, ylim in [
        (axes[0], trait, "Trait macro-$F_1$", (0.95, 1.005)),
        (axes[1], qwk, "Intensity QWK", (0.78, 0.92)),
    ]:
        bars = ax.bar(setups, vals, color=colors, edgecolor="black", linewidth=0.6, width=0.55)
        _annotate_bars(ax, bars, offset=0.002, fontsize=7)
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    from matplotlib.patches import Patch

    handles = [
        Patch(facecolor=COLORS["indep"], edgecolor="black", label="Independent MLP"),
        Patch(facecolor=COLORS["mtl"], edgecolor="black", label="Shared MTL"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=False,
        fontsize=6.5,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    _save(fig, "fig05_multitask")


def fig_loso() -> None:
    sources = [
        "ChatGPT",
        "Claude",
        "Copilot",
        "Deepseek",
        "Gemini",
        "Grok",
        "KimiK2",
        "LeChat",
        "MetaAI",
        "Perplexity",
    ]
    trait = {
        "TF-IDF LR": [0.976, 0.984, 0.984, 0.975, 0.928, 0.960, 0.787, 0.952, 0.920, 0.968],
        "MPNet LR": [0.992, 0.992, 0.976, 1.000, 0.959, 0.984, 0.952, 0.968, 0.952, 0.984],
        "MPNet MTL": [1.000, 0.992, 0.984, 0.984, 0.952, 0.984, 0.937, 0.968, 0.976, 0.984],
    }
    qwk = {
        "TF-IDF LR": [0.829, 0.780, 0.820, 0.652, 0.651, 0.676, 0.569, 0.711, 0.703, 0.855],
        "MPNet LR": [0.806, 0.787, 0.781, 0.655, 0.718, 0.836, 0.761, 0.686, 0.753, 0.819],
        "MPNet MTL": [0.912, 0.931, 0.857, 0.802, 0.756, 0.856, 0.893, 0.882, 0.799, 0.853],
    }
    colors = [COLORS["tfidf"], COLORS["mpnet"], COLORS["mpnet_mtl"]]
    keys = ["TF-IDF LR", "MPNet LR", "MPNet MTL"]

    fig, axes = plt.subplots(2, 1, figsize=(3.35, 4.8), sharex=True)
    x = np.arange(len(sources))
    width = 0.26

    for ax, data, ylabel, ylim, label_fs in [
        (axes[0], trait, "Trait macro-$F_1$", (0.72, 1.08), 4.6),
        (axes[1], qwk, "Intensity QWK", (0.48, 1.08), 4.6),
    ]:
        for i, (key, color) in enumerate(zip(keys, colors)):
            bars = ax.bar(
                x + (i - 1) * width,
                data[key],
                width,
                label=key,
                color=color,
                edgecolor="black",
                linewidth=0.4,
            )
            for bar, val in zip(bars, data[key]):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.012,
                    f"{val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=label_fs,
                    rotation=90,
                    clip_on=False,
                )
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle=":", linewidth=0.4, alpha=0.5)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(sources, rotation=55, ha="right", fontsize=6.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=False,
        fontsize=6.5,
        columnspacing=0.7,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save(fig, "fig06_loso_per_source")


if __name__ == "__main__":
    fig_system_vertical()
    fig_trait_macro_f1()
    fig_intensity_coral()
    fig_confusion_pair()
    fig_mtl()
    fig_loso()
    print("done ->", OUT)
