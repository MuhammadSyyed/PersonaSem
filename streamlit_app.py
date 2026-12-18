from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from app import audit, charts
from app.governance import (
    annotate_risks,
    build_model_card,
    confidence_display_policy,
    default_risk_register,
    load_risk_register,
    model_version_label,
    risk_register_path,
    safe_read_csv,
    save_risk_register,
    uncertainty_assessment,
)
from app.inference import load_bundle, load_encoder, predict_personality


root = Path(__file__).resolve().parent
data_path = root / "data" / "bigfive_dataset.csv"
outputs = root / "outputs"

st.set_page_config(
    page_title="Big Five semantic classifier",
    page_icon=":material/psychology:",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    frame = pd.read_csv(data_path)
    frame["char_len"] = frame["description"].astype(str).str.len()
    frame["word_len"] = frame["description"].astype(str).str.split().str.len()
    return frame


@st.cache_data(show_spinner=False)
def load_csv(rel: str) -> pd.DataFrame:
    return pd.read_csv(root / rel)


@st.cache_data(show_spinner=False)
def load_json(rel: str) -> dict:
    return json.loads((root / rel).read_text(encoding="utf-8"))


@st.cache_resource(show_spinner="Loading models…")
def get_bundle():
    return load_bundle()


@st.cache_resource(show_spinner="Loading sentence encoder…")
def get_encoder():
    return load_encoder()


def pct(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.1%}"


def num(value: float | None, digits: int = 3) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{value:.{digits}f}"


with st.sidebar:
    st.markdown("### Big Five demo")
    st.caption("Cross-source semantic classification of AI-generated personality descriptions.")
    st.badge("research demo", icon=":material/science:", color="teal")
    st.space("small")
    split_meta = load_json("outputs/splits/split_meta.json")
    st.metric("records", f"{split_meta['n_rows']:,}")
    st.metric("llm sources", len(split_meta["sources"]))
    st.metric("embedding", "MPNet base v2")
    st.space("medium")
    st.caption("Labels reflect intended synthetic traits, not clinical assessment.")
    st.caption("Governance view follows NIST AI RMF labels (GOVERN/MAP/MEASURE/MANAGE). Not a compliance claim.")

st.title("Big Five semantic classifier", icon=":material/psychology:")
st.caption("Explore the dataset, run live predictions, and review training and evaluation charts.")

tab_dataset, tab_predict, tab_training, tab_performance, tab_governance, tab_risk, tab_monitor, tab_audit = st.tabs(
    [
        ":material/database: Dataset",
        ":material/psychology: Predict",
        ":material/timeline: Training",
        ":material/analytics: Performance",
        ":material/gavel: Governance",
        ":material/shield: Risk",
        ":material/monitoring: Monitoring",
        ":material/history: Audit",
    ],
    on_change="rerun",
    key="main_tabs",
    default=":material/database: Dataset",
)

if tab_dataset.open:
    with tab_dataset:
        df = load_dataset()
        split_meta = load_json("outputs/splits/split_meta.json")
        exp_cfg = load_json("outputs/config/experiment_config.json")

        st.header("Dataset card", icon=":material/id_card:")
        card = st.container(border=True)
        with card:
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("rows", f"{len(df):,}")
            m2.metric("traits", df["trait"].nunique())
            m3.metric("levels", df["level"].nunique())
            m4.metric("sources", df["source"].nunique())
            m5.metric("avg chars", f"{df['char_len'].mean():.0f}")

            st.markdown(
                f"""
**Schema:** `trait`, `level`, `description`, `source`  
**Splits:** train {split_meta['counts']['train']} · val {split_meta['counts']['val']} · test {split_meta['counts']['test']}  
**Leakage control:** {exp_cfg['leakage_control']}  
**Representations:** TF-IDF and `{exp_cfg['mpnet_model']}`
"""
            )

        st.subheader("Distributions", icon=":material/bar_chart:")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.plotly_chart(
                charts.count_bar(df["trait"], "Trait counts", charts.palette[0]),
                width="stretch",
                alt="Balanced counts across five Big Five traits",
            )
        with c2:
            st.plotly_chart(
                charts.count_bar(df["level"].astype(str), "Intensity level counts", charts.palette[1]),
                width="stretch",
                alt="Exactly balanced intensity levels from 1 to 5",
            )
        with c3:
            st.plotly_chart(
                charts.count_bar(df["source"], "Source counts", charts.palette[2]),
                width="stretch",
                alt="Ten LLM sources each contributing 125 descriptions",
            )

        st.subheader("Text length and coverage", icon=":material/straighten:")
        l1, l2 = st.columns(2)
        with l1:
            st.plotly_chart(
                charts.length_hist(df["char_len"], "Description length in characters"),
                width="stretch",
                alt="Most descriptions cluster in a mid-length character range",
            )
        with l2:
            st.plotly_chart(
                charts.crosstab_heatmap(df, "trait", "level", "Trait × intensity coverage"),
                width="stretch",
                alt="Even coverage of intensity levels within each personality trait",
            )

        st.subheader("Sample rows", icon=":material/table:")
        source_filter = st.multiselect(
            "Filter sources",
            options=sorted(df["source"].unique()),
            default=[],
            key="eda_sources",
        )
        view = df if not source_filter else df[df["source"].isin(source_filter)]
        st.dataframe(
            view[["trait", "level", "source", "description", "char_len"]].head(200),
            width="stretch",
            hide_index=True,
            alt="Sample personality descriptions with trait level and source",
        )

if tab_predict.open:
    with tab_predict:
        st.header("Live prediction", icon=":material/psychology:")
        st.caption("Paste a personality description to estimate the Big Five trait and ordinal intensity.")
        st.warning(
            "Model output on synthetic text only. Not a psychological assessment. "
            "Do not use for diagnosis, screening, hiring, or other decisions about people.",
            icon=":material/warning:",
            title="Disclaimer",
        )

        df = load_dataset()
        sample_options = (
            df.sample(8, random_state=7)[["trait", "level", "source", "description"]]
            .reset_index(drop=True)
        )
        sample_labels = [
            f"{r.trait} · L{r.level} · {r.source}"
            for r in sample_options.itertuples(index=False)
        ]
        st.session_state["example_map"] = dict(
            zip(sample_labels, sample_options["description"].tolist())
        )

        def fill_example() -> None:
            pick = st.session_state.get("example_pick")
            mapping = st.session_state.get("example_map", {})
            if pick in mapping:
                st.session_state["predict_text"] = mapping[pick]

        mode = st.segmented_control(
            "Model stack",
            options=["mpnet + coral", "multi-task", "tfidf baseline"],
            default="mpnet + coral",
            key="predict_mode",
        )
        policy = confidence_display_policy(mode or "mpnet + coral")
        st.caption(policy["notes"])

        st.selectbox(
            "Quick example",
            options=["custom text"] + sample_labels,
            key="example_pick",
            on_change=fill_example,
        )

        panel = st.container(border=True)
        with panel:
            text = st.text_area(
                "Personality description",
                height=160,
                placeholder="Describe behavioral tendencies, social style, emotional patterns…",
                key="predict_text",
            )
            log_enabled = st.checkbox(
                "Save to audit log (hash of input only)",
                value=True,
                key="predict_log_enabled",
                help=audit.audit_policy_text(),
            )
            submitted = st.button(
                "Predict",
                type="primary",
                width="stretch",
                icon=":material/play_arrow:",
                key="predict_btn",
            )

        if submitted:
            if not str(text or "").strip():
                st.warning("Enter a description first.", icon=":material/edit_note:")
            else:
                with st.spinner("Running inference…"):
                    bundle = get_bundle()
                    encoder = None if mode == "tfidf baseline" else get_encoder()
                    result = predict_personality(text, mode or "mpnet + coral", bundle, encoder)
                    uncertainty = uncertainty_assessment(result)
                    result["uncertainty"] = uncertainty
                    st.session_state["last_result"] = result
                    st.session_state["last_bundle_levels"] = bundle["levels"]
                    st.session_state["last_predict_text"] = text

                    if log_enabled:
                        warning_status = "warning" if uncertainty["has_warning"] else "ok"
                        audit.log_prediction(
                            model_version=model_version_label(
                                result["mode"],
                                bundle.get("embedding_model"),
                            ),
                            predicted_trait=result.get("trait"),
                            predicted_level=result.get("intensity"),
                            confidence=audit.confidence_for_audit(result),
                            warning_status=warning_status,
                            input_text=text,
                        )
                        st.toast("Saved to audit log.", icon=":material/history:")

        if "last_result" in st.session_state:
            result = st.session_state["last_result"]
            levels = st.session_state.get("last_bundle_levels", [1, 2, 3, 4, 5])
            display = confidence_display_policy(result.get("mode", "mpnet + coral"))
            uncertainty = result.get("uncertainty") or uncertainty_assessment(result)

            if uncertainty.get("has_warning"):
                st.warning(
                    "\n\n".join(uncertainty["flags"]),
                    icon=":material/priority_high:",
                    title="Uncertainty warning",
                )

            top = st.container(border=True)
            with top:
                cols = st.columns(3 if result["intensity"] is not None else 2)
                cols[0].metric("predicted trait", result["trait"])
                if display["trait_confidence"] and result["trait_confidence"] is not None:
                    cols[1].metric("trait confidence", pct(result["trait_confidence"]))
                else:
                    cols[1].metric("trait confidence", "—")
                if result["intensity"] is not None:
                    cols[2].metric("intensity level", f"{result['intensity']} / 5")
                st.caption(result["detail"])

            p1, p2 = st.columns(2)
            with p1:
                if display["trait_probs"] and result.get("trait_probs"):
                    st.plotly_chart(
                        charts.probability_bars(result["trait_probs"], "Trait probabilities"),
                        width="stretch",
                        alt="Probability mass over the five Big Five traits",
                    )
                else:
                    st.info(
                        "No trait probabilities for this stack.",
                        icon=":material/info:",
                    )
            with p2:
                if result["intensity"] is None:
                    st.info(
                        "TF-IDF baseline in this demo predicts trait only. Switch to MPNet + CORAL or multi-task for intensity.",
                        icon=":material/info:",
                    )
                elif result["mode"] == "mpnet + coral":
                    st.plotly_chart(
                        charts.coral_threshold_bars(
                            result["intensity_probs"],
                            f"CORAL thresholds · predicted level {result['intensity']}",
                        ),
                        width="stretch",
                        alt="Ordinal CORAL threshold probabilities for intensity",
                    )
                    if display["intensity_confidence"] and result["intensity_confidence"] is not None:
                        st.metric(
                            display["intensity_conf_label"] or "ordinal indicator",
                            pct(result["intensity_confidence"]),
                        )
                        st.caption("Derived from CORAL thresholds, not a calibrated class probability.")
                elif display["intensity_probs"] and result.get("intensity_probs") is not None:
                    level_probs = {
                        str(level): float(prob)
                        for level, prob in zip(levels, result["intensity_probs"])
                    }
                    st.plotly_chart(
                        charts.probability_bars(
                            level_probs,
                            display["intensity_prob_label"] or "Intensity level probabilities",
                            charts.palette[1],
                        ),
                        width="stretch",
                        alt="Softmax probabilities over intensity levels 1 to 5",
                    )
                    if display["intensity_confidence"] and result["intensity_confidence"] is not None:
                        st.metric(
                            display["intensity_conf_label"] or "intensity confidence",
                            pct(result["intensity_confidence"]),
                        )
                else:
                    st.info(
                        "No intensity probability/confidence for this prediction.",
                        icon=":material/info:",
                    )

if tab_training.open:
    with tab_training:
        st.header("Training curves", icon=":material/timeline:")
        st.caption("Validation trajectories from neural training runs.")

        coral_hist = load_csv("outputs/histories/intensity_mpnet_coral_history.csv")
        mt_hist = load_csv("outputs/histories/multitask_shared_history.csv")
        ind_trait = load_csv("outputs/histories/independent_trait_history.csv")
        ind_intensity = load_csv("outputs/histories/independent_intensity_history.csv")

        t1, t2 = st.columns(2)
        with t1:
            st.plotly_chart(
                charts.training_lines(
                    coral_hist,
                    ["train_loss", "val_loss", "val_qwk", "val_mae"],
                    "CORAL ordinal intensity",
                ),
                width="stretch",
                alt="CORAL training loss falling while validation QWK rises",
            )
        with t2:
            st.plotly_chart(
                charts.training_lines(
                    mt_hist,
                    ["train_loss", "val_trait_macro_f1", "val_intensity_qwk", "val_intensity_mae"],
                    "Shared multi-task model",
                ),
                width="stretch",
                alt="Multi-task training improving trait F1 and intensity QWK",
            )

        t3, t4 = st.columns(2)
        with t3:
            y_cols = [c for c in ind_trait.columns if c != "epoch"]
            st.plotly_chart(
                charts.training_lines(ind_trait, y_cols[:4], "Independent trait head"),
                width="stretch",
                alt="Independent trait head validation metrics over epochs",
            )
        with t4:
            y_cols = [c for c in ind_intensity.columns if c != "epoch"]
            st.plotly_chart(
                charts.training_lines(ind_intensity, y_cols[:4], "Independent intensity head"),
                width="stretch",
                alt="Independent intensity head validation metrics over epochs",
            )

if tab_performance.open:
    with tab_performance:
        st.header("Evaluation overview", icon=":material/analytics:")

        trait = load_csv("outputs/metrics/trait_classification_summary.csv")
        intensity = load_csv("outputs/metrics/intensity_prediction_summary.csv")
        multitask = load_csv("outputs/metrics/multitask_comparison_summary.csv")
        loso = load_csv("outputs/loso/loso_per_source_metrics.csv")
        # Wide mean±std table (paper summary); long-form lives in loso_aggregate_mean_std.csv
        loso_agg = load_csv("outputs/loso/loso_paper_summary.csv")

        best_trait = trait.sort_values("macro_f1", ascending=False).iloc[0]
        best_intensity = intensity.sort_values("qwk", ascending=False).iloc[0]
        mt_trait = multitask[(multitask["setup"] == "shared_multitask") & (multitask["task"] == "trait")].iloc[0]
        loso_trait = loso_agg[(loso_agg["task"] == "trait") & (loso_agg["model"] == "logistic_regression") & (loso_agg["representation"] == "mpnet")].iloc[0]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("best trait macro-F1", num(best_trait["macro_f1"]), f"{best_trait['representation']} · {best_trait['model']}")
        k2.metric("best intensity QWK", num(best_intensity["qwk"]), f"{best_intensity['representation']} · {best_intensity['model']}")
        k3.metric("multi-task trait F1", num(mt_trait["macro_f1"]))
        k4.metric("LOSO mpnet trait F1", f"{loso_trait['macro_f1_mean']:.3f} ± {loso_trait['macro_f1_std']:.3f}")

        st.subheader("Representation and classifier comparison", icon=":material/leaderboard:")
        trait_plot = trait.copy()
        trait_plot["system"] = trait_plot["representation"] + " · " + trait_plot["model"]
        p1, p2 = st.columns(2)
        with p1:
            st.plotly_chart(
                charts.grouped_metric_bars(
                    trait_plot,
                    x="representation",
                    y="macro_f1",
                    color="model",
                    title="Trait classification · macro-F1",
                    y_label="macro-F1",
                ),
                width="stretch",
                alt="MPNet classifiers slightly ahead of TF-IDF on trait macro-F1",
            )
        with p2:
            intensity_plot = intensity.copy()
            intensity_plot["label"] = intensity_plot["model"]
            st.plotly_chart(
                charts.grouped_metric_bars(
                    intensity_plot,
                    x="representation",
                    y="qwk",
                    color="label",
                    title="Intensity prediction · quadratic weighted kappa",
                    y_label="QWK",
                ),
                width="stretch",
                alt="CORAL on MPNet leads intensity QWK among compared methods",
            )

        st.subheader("Multi-task vs independent", icon=":material/hub:")
        mt_plot = multitask.copy()
        mt_plot["score"] = mt_plot.apply(
            lambda r: r["macro_f1"] if r["task"] == "trait" else r["qwk"],
            axis=1,
        )
        mt_plot["score_name"] = mt_plot["task"].map(
            {"trait": "trait macro-F1", "intensity": "intensity QWK"}
        )
        st.plotly_chart(
            charts.grouped_metric_bars(
                mt_plot,
                x="score_name",
                y="score",
                color="setup",
                title="Shared multi-task versus independent heads",
                y_label="score",
            ),
            width="stretch",
            alt="Shared multi-task competitive with independent heads on both tasks",
        )

        st.subheader("Cross-source generalization", icon=":material/public:")
        loso_trait_rows = loso[loso["task"] == "trait"].copy()
        st.plotly_chart(
            charts.loso_bars(loso_trait_rows, "Leave-one-source-out trait macro-F1"),
            width="stretch",
            alt="Trait macro-F1 remains high across held-out LLM sources",
        )

        with st.expander("LOSO aggregate mean ± std", icon=":material/summarize:"):
            show = loso_agg.copy()
            st.dataframe(show, width="stretch", hide_index=True, alt="Aggregate LOSO metrics with mean and standard deviation")

        st.subheader("Confusion matrices", icon=":material/grid_on:")
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                charts.confusion_heatmap(
                    outputs / "reports" / "trait__mpnet__logistic_regression__confusion.json",
                    "Trait · MPNet logistic regression",
                ),
                width="stretch",
                alt="Trait confusion matrix mostly diagonal for MPNet logistic regression",
            )
        with c2:
            st.plotly_chart(
                charts.confusion_heatmap(
                    outputs / "reports" / "intensity__mpnet__coral__confusion.json",
                    "Intensity · MPNet CORAL",
                ),
                width="stretch",
                alt="Intensity CORAL errors concentrate on adjacent levels",
            )

        with st.expander("Raw metric tables", icon=":material/table_chart:"):
            st.markdown("**Trait classification**")
            st.dataframe(trait, width="stretch", hide_index=True, alt="Trait classification metric table")
            st.markdown("**Intensity prediction**")
            st.dataframe(intensity, width="stretch", hide_index=True, alt="Intensity prediction metric table")
            st.markdown("**Multi-task comparison**")
            st.dataframe(multitask, width="stretch", hide_index=True, alt="Multi-task comparison metric table")

if tab_governance.open:
    with tab_governance:
        st.header("Governance", icon=":material/gavel:")
        st.caption(
            "Mapped to NIST AI RMF function names for coursework. "
            "Not NIST certification or a compliance audit."
        )

        card = build_model_card()
        g1, g2 = st.columns(2)
        with g1:
            st.subheader("GOVERN · purpose & use", icon=":material/account_balance:")
            sources = ", ".join(card["dataset"].get("sources") or ["(missing)"])
            st.markdown(
                f"""
**Purpose.** Cross-source semantic classification of Big Five trait and intensity in synthetic text.

**Intended use.** {card['intended_use']}

**Data scope.** {card['dataset']['scope']}  
Sources: {sources}.
"""
            )
        with g2:
            st.subheader("MAP · limits", icon=":material/block:")
            st.markdown(
                """
**Do not use for**
- Diagnosis or clinical triage
- Assessing real individuals
- Hiring, admissions, lending, or similar screening
- Any decision with real-world stakes for a person

**Known limits**
- Text and labels come from LLM sources (style/prompt bias possible)
- Not a psychometric instrument
- Random-split metrics can overstate cross-source transfer
"""
            )

        st.subheader("MEASURE / MANAGE · model card", icon=":material/id_card:")
        missing = [k for k, v in card.get("artifacts_missing", {}).items() if v]
        if missing:
            st.warning(
                "Missing artifacts for this card: " + ", ".join(missing),
                icon=":material/folder_off:",
            )

        mc = st.container(border=True)
        with mc:
            m1, m2, m3 = st.columns(3)
            m1.metric("embedding", card["embedding_model"].split("/")[-1])
            m2.metric("records", f"{card['dataset'].get('n_rows') or '—':,}" if card["dataset"].get("n_rows") else "—")
            m3.metric("sources", len(card["dataset"].get("sources") or []))

            st.markdown("**Model / embedding**")
            st.markdown(
                f"- Embedding: `{card['embedding_model']}`\n"
                f"- Trait head: {card['heads']['trait']}\n"
                f"- Intensity head: {card['heads']['intensity']}\n"
                f"- Multi-task: {card['heads']['multitask']}"
            )

            st.markdown("**Dataset**")
            traits = ", ".join(card["dataset"].get("traits") or [])
            levels = ", ".join(str(x) for x in (card["dataset"].get("levels") or []))
            st.markdown(
                f"- Path: `{card['dataset'].get('path')}`\n"
                f"- Traits: {traits or '—'}\n"
                f"- Intensity levels: {levels or '—'}"
            )

            method = card.get("methodology") or {}
            st.markdown("**Methodology**")
            counts = method.get("splits") or {}
            st.markdown(
                f"- Splits: train {counts.get('train', '—')} · val {counts.get('val', '—')} · "
                f"test {counts.get('test', '—')}\n"
                f"- Stratify: `{method.get('stratify', '—')}`\n"
                f"- Leakage control: {method.get('leakage_control') or '—'}\n"
                f"- Seed: {method.get('random_seed', '—')}"
            )

            rs = card.get("random_split_results") or {}
            st.markdown("**Random-split results**")
            if not rs:
                st.caption("Metric tables not found.")
            else:
                lines = []
                if "best_trait" in rs:
                    bt = rs["best_trait"]
                    lines.append(
                        f"- Best trait: {bt['representation']} · {bt['model']} · "
                        f"macro-F1 {bt['macro_f1']:.3f}"
                    )
                if "best_intensity" in rs:
                    bi = rs["best_intensity"]
                    lines.append(
                        f"- Best intensity: {bi['representation']} · {bi['model']} · "
                        f"QWK {bi['qwk']:.3f}"
                    )
                if "multitask_trait_macro_f1" in rs:
                    lines.append(f"- Multi-task trait macro-F1: {rs['multitask_trait_macro_f1']:.3f}")
                if "multitask_intensity_qwk" in rs:
                    lines.append(f"- Multi-task intensity QWK: {rs['multitask_intensity_qwk']:.3f}")
                st.markdown("\n".join(lines))

            loso = card.get("loso_results") or {}
            st.markdown("**LOSO results**")
            if not loso:
                st.caption("LOSO summary not found.")
            else:
                lines = []
                if "mpnet_logreg_trait" in loso:
                    r = loso["mpnet_logreg_trait"]
                    lines.append(
                        f"- MPNet logistic regression trait: "
                        f"{r['macro_f1_mean']:.3f} ± {r['macro_f1_std']:.3f} macro-F1"
                    )
                if "mpnet_logreg_intensity" in loso and loso["mpnet_logreg_intensity"].get("qwk_mean") is not None:
                    r = loso["mpnet_logreg_intensity"]
                    lines.append(
                        f"- MPNet logistic regression intensity: "
                        f"{r['qwk_mean']:.3f} ± {r['qwk_std']:.3f} QWK"
                    )
                if "mpnet_multitask_trait" in loso:
                    r = loso["mpnet_multitask_trait"]
                    lines.append(
                        f"- MPNet multi-task trait: "
                        f"{r['macro_f1_mean']:.3f} ± {r['macro_f1_std']:.3f} macro-F1"
                    )
                st.markdown("\n".join(lines) if lines else "No matching LOSO rows.")

            st.markdown("**Limitations**")
            st.markdown("\n".join(f"- {item}" for item in card.get("limitations") or []))

if tab_risk.open:
    with tab_risk:
        st.header("Risk", icon=":material/shield:")
        st.caption(
            "Score = Likelihood × Impact. "
            "Low 1-4 · Moderate 5-9 · High 10-16 · Critical 17-25."
        )
        st.caption(f"Saved to `{risk_register_path.as_posix()}`.")

        register = load_risk_register()
        edited = st.data_editor(
            register,
            num_rows="dynamic",
            width="stretch",
            hide_index=True,
            key="risk_register_editor",
            alt="Risk register with likelihood, impact, score, and mitigation",
            column_config={
                "risk_id": st.column_config.TextColumn("ID", width="small"),
                "risk": st.column_config.TextColumn("Risk", width="large"),
                "category": st.column_config.TextColumn("Category"),
                "likelihood": st.column_config.NumberColumn("Likelihood", min_value=1, max_value=5, step=1),
                "impact": st.column_config.NumberColumn("Impact", min_value=1, max_value=5, step=1),
                "risk_score": st.column_config.NumberColumn("Score", disabled=True),
                "risk_level": st.column_config.TextColumn("Level", disabled=True),
                "mitigation": st.column_config.TextColumn("Mitigation", width="large"),
                "status": st.column_config.SelectboxColumn(
                    "Status",
                    options=["Open", "Mitigated", "Monitoring", "Accepted"],
                ),
                "rmf_function": st.column_config.TextColumn("RMF"),
            },
        )

        scored = annotate_risks(edited)
        c1, c2, c3 = st.columns([1, 1, 2], vertical_alignment="bottom")
        with c1:
            if st.button("Save risk register", type="primary", icon=":material/save:", key="save_risks"):
                save_risk_register(scored)
                st.success("Risk register saved.", icon=":material/check_circle:")
        with c2:
            if st.button("Reset defaults", icon=":material/restart_alt:", key="reset_risks"):
                save_risk_register(default_risk_register())
                st.rerun()
        with c3:
            counts = scored["risk_level"].value_counts() if "risk_level" in scored.columns else pd.Series(dtype=int)
            summary = " · ".join(f"{level}: {int(counts.get(level, 0))}" for level in ["Critical", "High", "Moderate", "Low"])
            st.caption(summary or "No risks listed.")

        st.dataframe(
            scored[["risk_id", "risk", "likelihood", "impact", "risk_score", "risk_level", "status"]],
            width="stretch",
            hide_index=True,
            alt="Scored risk summary",
        )

if tab_monitor.open:
    with tab_monitor:
        st.header("Monitoring", icon=":material/monitoring:")
        st.caption("Uses saved evaluation files only (no live production metrics).")
        st.info(
            "Random-split scores can look better than held-out source performance. "
            "Check LOSO / per-source tables for transfer.",
            icon=":material/travel_explore:",
            title="Cross-source note",
        )

        trait = safe_read_csv("outputs/metrics/trait_classification_summary.csv")
        intensity = safe_read_csv("outputs/metrics/intensity_prediction_summary.csv")
        multitask = safe_read_csv("outputs/metrics/multitask_comparison_summary.csv")
        loso = safe_read_csv("outputs/loso/loso_per_source_metrics.csv")
        loso_agg = safe_read_csv("outputs/loso/loso_paper_summary.csv")

        st.subheader("Overall performance", icon=":material/speed:")
        if trait is None and intensity is None:
            st.warning("Overall metric tables are missing.", icon=":material/folder_off:")
        else:
            cols = st.columns(4)
            if trait is not None and not trait.empty:
                best_trait = trait.sort_values("macro_f1", ascending=False).iloc[0]
                cols[0].metric(
                    "best trait macro-F1",
                    num(best_trait["macro_f1"]),
                    f"{best_trait['representation']} · {best_trait['model']}",
                )
            else:
                cols[0].metric("best trait macro-F1", "—")
            if intensity is not None and not intensity.empty:
                best_intensity = intensity.sort_values("qwk", ascending=False).iloc[0]
                cols[1].metric(
                    "best intensity QWK",
                    num(best_intensity["qwk"]),
                    f"{best_intensity['representation']} · {best_intensity['model']}",
                )
            else:
                cols[1].metric("best intensity QWK", "—")
            if multitask is not None and not multitask.empty:
                mt_trait = multitask[
                    (multitask["setup"] == "shared_multitask") & (multitask["task"] == "trait")
                ]
                cols[2].metric(
                    "multi-task trait F1",
                    num(float(mt_trait.iloc[0]["macro_f1"])) if not mt_trait.empty else None,
                )
            else:
                cols[2].metric("multi-task trait F1", "—")
            if loso_agg is not None and not loso_agg.empty:
                loso_trait = loso_agg[
                    (loso_agg["task"] == "trait")
                    & (loso_agg["model"] == "logistic_regression")
                    & (loso_agg["representation"] == "mpnet")
                ]
                if not loso_trait.empty:
                    r = loso_trait.iloc[0]
                    cols[3].metric(
                        "LOSO mpnet trait F1",
                        f"{r['macro_f1_mean']:.3f} ± {r['macro_f1_std']:.3f}",
                    )
                else:
                    cols[3].metric("LOSO mpnet trait F1", "—")
            else:
                cols[3].metric("LOSO mpnet trait F1", "—")

        st.subheader("Source-wise LOSO", icon=":material/public:")
        if loso is None or loso.empty:
            st.warning("LOSO per-source metrics file is missing.", icon=":material/folder_off:")
        else:
            loso_trait_rows = loso[loso["task"] == "trait"].copy()
            st.plotly_chart(
                charts.loso_bars(loso_trait_rows, "Leave-one-source-out trait macro-F1"),
                width="stretch",
                alt="Trait macro-F1 across held-out sources",
            )
            if loso_agg is not None and not loso_agg.empty:
                st.dataframe(
                    loso_agg,
                    width="stretch",
                    hide_index=True,
                    alt="LOSO mean and std summary",
                )

        st.subheader("Configuration comparisons", icon=":material/tune:")
        if trait is not None and not trait.empty:
            trait_plot = trait.copy()
            st.plotly_chart(
                charts.grouped_metric_bars(
                    trait_plot,
                    x="representation",
                    y="macro_f1",
                    color="model",
                    title="Trait · macro-F1",
                    y_label="macro-F1",
                ),
                width="stretch",
                alt="Trait macro-F1 by representation and model",
            )
        else:
            st.caption("Trait metrics missing.")

        if intensity is not None and not intensity.empty:
            intensity_plot = intensity.copy()
            intensity_plot["label"] = intensity_plot["model"]
            st.plotly_chart(
                charts.grouped_metric_bars(
                    intensity_plot,
                    x="representation",
                    y="qwk",
                    color="label",
                    title="Intensity · QWK",
                    y_label="QWK",
                ),
                width="stretch",
                alt="Intensity QWK by representation and model",
            )
        else:
            st.caption("Intensity metrics missing.")

        if multitask is not None and not multitask.empty:
            mt_plot = multitask.copy()
            mt_plot["score"] = mt_plot.apply(
                lambda r: r["macro_f1"] if r["task"] == "trait" else r["qwk"],
                axis=1,
            )
            mt_plot["score_name"] = mt_plot["task"].map(
                {"trait": "trait macro-F1", "intensity": "intensity QWK"}
            )
            st.plotly_chart(
                charts.grouped_metric_bars(
                    mt_plot,
                    x="score_name",
                    y="score",
                    color="setup",
                    title="Multi-task vs independent",
                    y_label="score",
                ),
                width="stretch",
                alt="Multi-task versus independent heads",
            )
        else:
            st.caption("Multi-task metrics missing.")

if tab_audit.open:
    with tab_audit:
        st.header("Audit", icon=":material/history:")
        st.caption(audit.audit_policy_text())

        limit = st.slider("Rows to show", min_value=10, max_value=500, value=100, step=10, key="audit_limit")
        total = audit.history_count()
        st.metric("logged predictions", f"{total:,}")

        history = audit.fetch_history(limit=limit)
        if history.empty:
            st.info(
                "No rows yet. Run Predict with audit logging on.",
                icon=":material/inbox:",
            )
        else:
            display = history.copy()
            if "confidence" in display.columns:
                display["confidence"] = display["confidence"].map(
                    lambda v: None if pd.isna(v) else round(float(v), 4)
                )
            st.dataframe(
                display,
                width="stretch",
                hide_index=True,
                alt="Prediction audit log",
                column_config={
                    "id": st.column_config.NumberColumn("ID"),
                    "timestamp": st.column_config.TextColumn("Timestamp (UTC)"),
                    "model_version": st.column_config.TextColumn("Model version"),
                    "predicted_trait": st.column_config.TextColumn("Trait"),
                    "predicted_level": st.column_config.NumberColumn("Level"),
                    "confidence": st.column_config.NumberColumn("Confidence", format="%.4f"),
                    "warning_status": st.column_config.TextColumn("Warning"),
                    "input_hash": st.column_config.TextColumn("Input hash"),
                },
            )
