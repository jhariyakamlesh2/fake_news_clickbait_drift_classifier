"""Fake News & Clickbait Headline Drift Classifier — Streamlit dashboard."""
from html import escape
import json
import os
import sqlite3
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix as compute_confusion_matrix
# app.py (Line 21)

import config
from src.database import (
    get_history,
    get_prediction_summary,
    get_prediction_trend,
    init_db,
    save_predictions,
)
from src.ai_explanation import AIExplanationError, generate_ai_explanation
from src.explainability import explain_headline
from src.fact_check import FactCheckError, fact_check_claim
from src.model_evaluation import plot_confusion_matrix, plot_model_comparison
from src.model_training import ModelNotFoundError
from src.prediction import load_predictor
from src.report_generator import build_prediction_pdf
from dotenv import load_dotenv

load_dotenv()

# Read environment variables
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

st.set_page_config(
    page_title="NewsLens AI | News intelligence",
    page_icon=":material/radar:",
    layout="wide",
)

st.markdown(
    """
    <style>
    .top-nav-brand {
        align-items: center;
        display: flex;
        gap: .55rem;
        min-height: 44px;
        white-space: nowrap;
        margin-bottom: .65rem;
    }
    .top-nav-brand__mark {
        align-items: center;
        background: linear-gradient(135deg, #3679d6, #7652ed);
        border-radius: 12px;
        color: #fff;
        display: inline-flex;
        height: 38px;
        justify-content: center;
        width: 38px;
    }
    .top-nav-brand__text {
        color: #24354f;
        font-family: Inter, "Segoe UI", sans-serif;
        font-size: 1rem;
        font-weight: 750;
    }
    .top-nav-brand__text span {
        color: #7652ed;
    }
    .st-key-sidebar_navigation button {
        border-radius: .65rem;
        font-family: Inter, "Segoe UI", sans-serif;
        font-size: .86rem;
        font-weight: 600;
        min-height: 2.3rem;
        transition: background .16s ease, border-color .16s ease, color .16s ease, transform .16s ease;
    }
    .st-key-sidebar_navigation button[kind="primary"] {
        background: linear-gradient(110deg, #3679d6, #7652ed);
        border-color: transparent;
        color: #fff;
    }
    .st-key-sidebar_navigation button:hover {
        transform: translateX(2px);
    }
    [data-testid="stHeader"] {
        background: rgba(244, 245, 250, .92);
        border-bottom: 1px solid #e7e8f0;
        backdrop-filter: blur(14px);
    }
    .hero, .page-header, .result-card, .kpi-card {
        font-family: Inter, "Segoe UI", ui-sans-serif, system-ui, sans-serif;
    }
    .hero {
        padding: 1.7rem 1.9rem;
        border: 1px solid #ddd6fe;
        border-radius: 22px;
        background:
            radial-gradient(ellipse at 88% 0%, rgba(6, 182, 212, .14), transparent 36%),
            linear-gradient(118deg, #f3e8ff 0%, #eff6ff 54%, #ecfeff 100%);
        box-shadow: 0 14px 34px rgba(71, 85, 105, .11);
        margin: .25rem 0 1.25rem;
    }
    .hero-kicker, .page-kicker {
        color: #8a650b;
        font-size: .74rem;
        font-weight: 700;
        letter-spacing: .14em;
        text-transform: uppercase;
    }
    .hero h1, .page-title {
        color: #254f88;
        background: linear-gradient(100deg, #2f67c7 0%, #3679d6 58%, #a87908 100%);
        background-clip: text;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: clamp(1.8rem, 4vw, 2.65rem);
        letter-spacing: -.04em;
        line-height: 1.13;
        margin: .55rem 0 .4rem;
    }
    .hero p {
        color: #334155;
        font-size: 1rem;
        line-height: 1.6;
        margin: 0;
        max-width: 760px;
    }
    .page-title { margin: .15rem 0 .35rem; }
    .page-title--purple, .page-title--pink, .page-title--blue,
    .page-title--orange, .page-title--green {
        background-image: linear-gradient(100deg, #2f67c7, #a87908);
    }
    .page-description {
        color: #475569;
        font-size: 1rem;
        margin: 0 0 1.1rem;
    }
    .kpi-card {
        border: 1px solid rgba(148, 163, 184, .27);
        border-radius: 18px;
        min-height: 145px;
        padding: 1.05rem 1.1rem;
        box-shadow: 0 8px 22px rgba(51, 65, 85, .08);
        transition: transform .18s ease, box-shadow .18s ease;
    }
    .kpi-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 14px 28px rgba(51, 65, 85, .14);
    }
    .kpi-card__top {
        align-items: center;
        display: flex;
        gap: .55rem;
    }
    .kpi-card__icon {
        font-size: 1.1rem;
        font-weight: 700;
    }
    .kpi-card__label {
        color: #475569;
        font-size: .82rem;
        font-weight: 650;
    }
    .kpi-card__value {
        font-size: 1.75rem;
        font-weight: 750;
        letter-spacing: -.035em;
        line-height: 1.2;
        margin: .55rem 0 .25rem;
    }
    .kpi-card__note {
        color: #475569;
        font-size: .78rem;
        line-height: 1.4;
        margin: 0;
    }
    .kpi-card--purple { background: linear-gradient(145deg, #f3e8ff, #fff 82%); }
    .kpi-card--purple .kpi-card__icon, .kpi-card--purple .kpi-card__value { color: #2f67c7; }
    .kpi-card--pink { background: linear-gradient(145deg, #fce7f3, #fff 82%); }
    .kpi-card--pink .kpi-card__icon, .kpi-card--pink .kpi-card__value { color: #be185d; }
    .kpi-card--yellow { background: linear-gradient(145deg, #fef3c7, #fff 82%); }
    .kpi-card--yellow .kpi-card__icon, .kpi-card--yellow .kpi-card__value { color: #8a650b; }
    .kpi-card--green { background: linear-gradient(145deg, #dcfce7, #fff 82%); }
    .kpi-card--green .kpi-card__icon, .kpi-card--green .kpi-card__value { color: #047857; }
    .kpi-card--blue { background: linear-gradient(145deg, #e0f2fe, #fff 82%); }
    .kpi-card--blue .kpi-card__icon, .kpi-card--blue .kpi-card__value { color: #1d4ed8; }
    .kpi-card--cyan { background: linear-gradient(145deg, #cffafe, #fff 82%); }
    .kpi-card--cyan .kpi-card__icon, .kpi-card--cyan .kpi-card__value { color: #0e7490; }
    .result-card {
        background: linear-gradient(150deg, #fff 0%, #f8faff 100%);
        border: 1px solid #e2e8f0;
        border-radius: 18px;
        padding: 1.1rem 1.2rem;
        min-height: 130px;
        margin: .25rem 0 .8rem;
        box-shadow: 0 10px 24px rgba(51, 65, 85, .09);
    }
    .result-kicker {
        color: #475569;
        font-size: .74rem;
        font-weight: 700;
        letter-spacing: .1em;
        text-transform: uppercase;
    }
    .result-value {
        font-size: 1.6rem;
        font-weight: 700;
        letter-spacing: -.025em;
        margin: .35rem 0;
    }
    .result-note { color: #334155; font-size: .88rem; }
    .subtle-note { color: #475569; font-size: .9rem; }
    .st-key-analyze_headline button {
        background: linear-gradient(100deg, #2f67c7, #a87908);
        border: 0;
        box-shadow: 0 7px 18px rgba(47, 103, 199, .22);
        color: #fff;
        transition: transform .18s ease, box-shadow .18s ease;
    }
    .st-key-analyze_headline button:hover {
        box-shadow: 0 11px 22px rgba(47, 103, 199, .3);
        transform: translateY(-2px);
    }
    @media (max-width: 700px) {
        .hero { padding: 1.25rem; border-radius: 16px; }
        .result-card { min-height: 0; }
        .kpi-card { min-height: 0; }
    }
    .page-header { margin: .15rem 0 1rem; }
    .page-title {
        color: #254f88;
        background: none;
        background-clip: border-box;
        -webkit-background-clip: border-box;
        -webkit-text-fill-color: #254f88;
        font-size: clamp(1.65rem, 3vw, 2.15rem);
        letter-spacing: -.035em;
    }
    .page-title--purple, .page-title--pink, .page-title--blue,
    .page-title--orange, .page-title--green { background-image: none; }
    .page-description { color: #6b6c80; font-size: .94rem; }
    .kpi-card {
        min-height: 132px;
        border-radius: 15px;
        box-shadow: 0 5px 16px rgba(36, 35, 65, .06);
    }
    .result-card {
        border-radius: 15px;
        box-shadow: 0 5px 16px rgba(36, 35, 65, .06);
    }
    .subtle-note { color: #65677b; }
    </style>
    """,
    unsafe_allow_html=True,
)

config.ensure_directories()
init_db()

PAGES = [
    "Dashboard",
    "Headline Analyzer",
    "News Classification",
    "Clickbait Detection",
    "Batch Analyzer",
    "Data Drift Monitoring",
    "Trend Analysis",
    "Dataset Explorer",
    "Prediction History",
    "Model Performance",
    "Settings",
    "About Project",
]

PAGE_ICONS = {
    "Dashboard": ":material/dashboard:",
    "Headline Analyzer": ":material/search:",
    "News Classification": ":material/article:",
    "Clickbait Detection": ":material/ads_click:",
    "Batch Analyzer": ":material/upload_file:",
    "Data Drift Monitoring": ":material/query_stats:",
    "Trend Analysis": ":material/trending_up:",
    "Dataset Explorer": ":material/table_chart:",
    "Prediction History": ":material/history:",
    "Model Performance": ":material/monitoring:",
    "Settings": ":material/settings:",
    "About Project": ":material/info:",
}

PAGE_GROUPS = {
    "Headline Analysis": (
        "Headline Analyzer",
        "News Classification",
        "Clickbait Detection",
        "Batch Analyzer",
    ),
    "Data Intelligence": (
        "Data Drift Monitoring",
        "Trend Analysis",
        "Dataset Explorer",
    ),
    "Reports & Analytics": (
        "Prediction History",
        "Model Performance",
    ),
    "System": (
        "Settings",
        "About Project",
    ),
}

GROUP_ICONS = {
    "Headline Analysis": ":material/subject:",
    "Data Intelligence": ":material/insights:",
    "Reports & Analytics": ":material/analytics:",
    "System": ":material/settings:",
}

STATUS_COLORS = {
    "Fake": "#dc2626",
    "Clickbait": "#b45309",
    "Real": "#047857",
    "Non-Clickbait": "#047857",
    "Uncertain": "#6d28d9",
    "Invalid": "#475569",
}


@st.cache_resource
def get_model(task):
    if task == "fake":
        chrono_dir = config.MODELS_DIR / "fake_news_chrono_model"
        if (chrono_dir / "pipeline.joblib").exists():
            return load_predictor("fake", model_dir=chrono_dir)
    return load_predictor(task)


def model_metadata(task):
    if task == "fake" and (
        config.MODELS_DIR / "fake_news_chrono_model" / "metadata.json"
    ).exists():
        model_dir = config.MODELS_DIR / "fake_news_chrono_model"
    else:
        model_dir = config.MODELS_DIR / (
            "fake_news_model" if task == "fake" else "clickbait_model"
        )
    path = model_dir / "metadata.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def run_prediction(task, headlines, threshold=None):
    result = get_model(task).predict(headlines, threshold=threshold)
    save_predictions(task, result)
    return result


def get_gemini_api_key():
    try:
        return st.secrets["GEMINI_API_KEY"] or GEMINI_API_KEY
    except (KeyError, st.errors.StreamlitSecretNotFoundError):
        return GEMINI_API_KEY


def show_ai_explanation(headline, predictions):
    try:
        with st.spinner("Generating AI explanation…"):
            explanation = generate_ai_explanation(
                headline,
                predictions,
                api_key=get_gemini_api_key(),
            )
        st.info(explanation)
        return "Complete"
    except (AIExplanationError, ValueError) as exc:
        st.warning(f"AI-powered explanation unavailable: {exc}")
        return "Unavailable"


def show_analysis_statuses(ml_status, explanation_status, fact_check_status):
    with st.container(border=True):
        st.markdown("**Component status**")
        columns = st.columns(3)
        for column, label, status in zip(
            columns,
            ("ML predictions", "AI explanation", "Live Fact-Check"),
            (ml_status, explanation_status, fact_check_status),
        ):
            message = f"{label}: {status}"
            if status == "Complete":
                column.success(message)
            elif status == "Unavailable":
                column.warning(message)
            elif status == "Not run":
                column.info(message)
            elif status == "Not requested":
                column.info(message)
            else:
                column.error(message)


def show_results(results, task, key):
    st.dataframe(
        results,
        width="stretch",
        hide_index=True,
        alt=f"{task.title()} headline prediction results",
    )
    st.download_button(
        "Download results CSV",
        results.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"{task}_headline_results.csv",
        mime="text/csv",
        key=f"{key}_csv",
    )
    pdf = build_prediction_pdf(results, task)
    st.download_button(
        "Download PDF report",
        pdf.getvalue(),
        file_name=f"{task}_analysis_report.pdf",
        mime="application/pdf",
        key=f"{key}_pdf",
    )


def styled_figure(fig, height=None):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={"color": "#1E293B", "family": 'Inter, "Segoe UI", sans-serif'},
        margin={"l": 12, "r": 12, "t": 32, "b": 12},
        legend={"bgcolor": "rgba(255,255,255,.85)", "font": {"color": "#334155"}},
        hoverlabel={"bgcolor": "#FFFFFF", "bordercolor": "#CBD5E1", "font": {"color": "#1E293B"}},
        xaxis={"gridcolor": "#E8EAF2", "zerolinecolor": "#D9DBE6", "tickfont": {"color": "#686A7D"}},
        yaxis={"gridcolor": "#E8EAF2", "zerolinecolor": "#D9DBE6", "tickfont": {"color": "#686A7D"}},
    )
    if height is not None:
        fig.update_layout(height=height)
    return fig


def show_page_header(title, description, tone="blue"):
    st.markdown(
        f'<header class="page-header"><p class="page-kicker">NewsLens AI · Intelligence</p>'
        f'<h1 class="page-title page-title--{tone}">{escape(title)}</h1>'
        f'<p class="page-description">{escape(description)}</p></header>',
        unsafe_allow_html=True,
    )


def summary_count(summary, task=None, status=None):
    selected = summary
    if task is not None:
        selected = selected[selected["task"] == task]
    if status is not None:
        selected = selected[selected["status"] == status]
    return int(selected["count"].sum()) if not selected.empty else 0


def show_kpi_card(column, label, value, description, icon, tone):
    accessible_name = escape(f"{label}: {value}. {description}")
    column.markdown(
        f"""
        <article class="kpi-card kpi-card--{tone}" role="group" aria-label="{accessible_name}">
            <div class="kpi-card__top">
                <span class="kpi-card__icon" aria-hidden="true">{escape(icon)}</span>
                <span class="kpi-card__label">{escape(label)}</span>
            </div>
            <div class="kpi-card__value">{escape(value)}</div>
            <p class="kpi-card__note">{escape(description)}</p>
        </article>
        """,
        unsafe_allow_html=True,
    )


def show_prediction_card(column, task, title, result, headline):
    status = str(result["status"])
    confidence = result["confidence"]
    color = STATUS_COLORS.get(status, "#94a3b8")
    confidence_text = (
        f"{confidence:.1%}"
        if pd.notna(confidence)
        else "Unavailable"
    )

    column.markdown(
        f"""
        <div class="result-card" style="border-left:5px solid {color}">
            <div class="result-kicker">{escape(title)}</div>
            <div class="result-value" style="color:{color}">{escape(status)}</div>
            <div class="result-note">Model confidence: {confidence_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    probability = result["probability"]

    if pd.notna(probability):
        predictor = get_model(task)

        positive = float(probability)
        negative = 1.0 - positive

        figure = go.Figure(
            go.Bar(
                x=[positive, negative],
                y=[predictor.positive_label, predictor.negative_label],
                orientation="h",
                marker_color=["#8b5cf6", "#06b6d4"],
                text=[f"{positive:.1%}", f"{negative:.1%}"],
                textposition="auto",
                hovertemplate="%{y}: %{x:.1%}<extra></extra>",
            )
        )

        figure.update_layout(
            xaxis={"range": [0, 1], "tickformat": ".0%", "title": None},
            yaxis={"title": None},
            showlegend=False,
        )

        column.plotly_chart(
            styled_figure(figure, 160),
            width="stretch",
            config={"displayModeBar": False},
            key=f"{task}_probability",
        )
    else:
        column.caption("No probability score is available for this input.")

    # Generate model explanation
    try:
        predictor = get_model(task)
        explanation = explain_headline(
            predictor,
            headline,
            top_n=8,
        )

        if explanation.get("valid"):
            column.info(explanation["summary"])
        else:
            column.warning(explanation.get("reason", "Explanation unavailable."))

    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        column.warning(f"Explanation unavailable: {exc}")

def classification_report_from_matrix(confusion):
    labels = confusion.get("labels", [])
    matrix = confusion.get("matrix", [])
    if len(labels) != 2 or len(matrix) != 2 or any(len(row) != 2 for row in matrix):
        return pd.DataFrame()
    tn, fp = matrix[0]
    fn, tp = matrix[1]

    def scores(precision_num, precision_den, recall_num, recall_den):
        precision = precision_num / precision_den if precision_den else 0.0
        recall = recall_num / recall_den if recall_den else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return precision, recall, f1

    negative_scores = scores(tn, tn + fn, tn, tn + fp)
    positive_scores = scores(tp, tp + fp, tp, tp + fn)
    return pd.DataFrame(
        [
            dict(zip(["precision", "recall", "f1-score"], negative_scores), label=labels[0], support=tn + fp),
            dict(zip(["precision", "recall", "f1-score"], positive_scores), label=labels[1], support=fn + tp),
        ]
    )[["label", "precision", "recall", "f1-score", "support"]]


def show_single_task_analyzer(task, title, description, tone):
    show_page_header(title, description, tone)
    headline = st.text_area(
        "News headline",
        height=125,
        key=f"{task}_headline_input",
        placeholder="Paste a headline to analyze…",
        help="The model analyzes headline text only; it does not inspect the full article.",
    )
    include_ai_explanation = st.checkbox(
        "Add optional AI-powered explanation",
        key=f"{task}_ai_explanation",
        help="Uses Gemini to explain the classifier output; it does not verify facts "
        "and may use API quota.",
    )
    analyze_col, clear_col = st.columns([1, 1], vertical_alignment="center")
    analyze = analyze_col.button(
        "Run analysis",
        type="primary",
        icon=":material/auto_awesome:",
        key=f"{task}_analyze",
    )
    clear_col.button(
        "Clear input",
        icon=":material/backspace:",
        on_click=lambda: st.session_state.__setitem__(f"{task}_headline_input", ""),
        key=f"{task}_clear",
    )
    if analyze:
        if not headline.strip():
            st.error("Enter a headline before running analysis.")
        else:
            try:
                with st.spinner("Running the trained model…"):
                    result = run_prediction(
                        task,
                        [headline],
                        threshold=st.session_state["prediction_threshold"],
                    ).iloc[0].to_dict()
                show_prediction_card(
    st.container(),
    task,
    title,
    result,
    headline,
)
                st.caption(
                    "Confidence is the model's score, not evidence that the headline is true."
                )
                if include_ai_explanation:
                    show_ai_explanation(headline, {title: result})
            except (ModelNotFoundError, OSError, ValueError, TypeError, sqlite3.Error) as exc:
                st.error(f"Analysis could not be completed: {exc}")


@st.cache_data(show_spinner=False)
def load_dataset_preview(file_path, max_rows):
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(file_path, encoding=encoding, nrows=max_rows)
        except UnicodeDecodeError:
            continue
    raise UnicodeError(f"Could not decode {Path(file_path).name}.")


def available_datasets():
    datasets = {}
    for folder in ("raw", "processed", "reference", "incoming"):
        directory = config.DATA_DIR / folder
        if directory.exists():
            for path in sorted(directory.glob("*.csv")):
                datasets[f"{folder} / {path.name}"] = path
    return datasets


def apply_prediction_threshold():
    st.session_state["prediction_threshold"] = st.session_state[
        "prediction_threshold_widget"
    ]


def reset_prediction_threshold():
    st.session_state["prediction_threshold"] = config.UNCERTAIN_THRESHOLD
    st.session_state["prediction_threshold_widget"] = config.UNCERTAIN_THRESHOLD


if "prediction_threshold" not in st.session_state:
    st.session_state["prediction_threshold"] = config.UNCERTAIN_THRESHOLD


if st.session_state.get("page_navigation") not in PAGES:
    st.session_state["page_navigation"] = "Dashboard"


def select_page(page_name):
    st.session_state["page_navigation"] = page_name


with st.sidebar:
    st.markdown(
        '<div class="top-nav-brand">'
        '<span class="top-nav-brand__mark" aria-hidden="true">NL</span>'
        '<div class="top-nav-brand__text">NewsLens <span>AI</span></div>'
        "</div>",
        unsafe_allow_html=True,
    )
    compact_navigation = st.toggle(
        "Icon-only mode",
        key="compact_navigation",
        help="Show navigation icons without page labels.",
    )
    with st.container(key="sidebar_navigation"):
        page = st.session_state["page_navigation"]
        dashboard_label = "" if compact_navigation else "Dashboard"
        st.button(
            dashboard_label,
            key="nav_page_dashboard",
            help="Dashboard" if compact_navigation else None,
            icon=PAGE_ICONS["Dashboard"],
            type="primary" if page == "Dashboard" else "secondary",
            width="stretch",
            on_click=select_page,
            args=("Dashboard",),
        )
        for group, group_pages in PAGE_GROUPS.items():
            with st.expander(
                group,
                expanded=page in group_pages,
                icon=GROUP_ICONS[group],
                type="compact",
            ):
                for page_name in group_pages:
                    st.button(
                        "" if compact_navigation else page_name,
                        key=f"nav_page_{page_name.lower().replace(' ', '_')}",
                        help=page_name if compact_navigation else None,
                        icon=PAGE_ICONS[page_name],
                        type="primary" if page == page_name else "secondary",
                        width="stretch",
                        on_click=select_page,
                        args=(page_name,),
                    )

page = st.session_state["page_navigation"]


if page == "Dashboard":
    show_page_header(
        "News intelligence dashboard",
        "A live view of saved headline checks and the current trained model evaluation.",
        "purple",
    )
    summary = get_prediction_summary()
    fake_meta = model_metadata("fake")
    clickbait_meta = model_metadata("clickbait")
    fake_accuracy = fake_meta.get("test_metrics", {}).get("accuracy")
    kpis = [
        ("Saved predictions", f"{int(summary['count'].sum()):,}", "Saved in local history", "▤", "purple"),
        ("Fake-risk flags", f"{summary_count(summary, 'fake', 'Fake'):,}", "Fake class from the fake-risk model", "!", "pink"),
        ("Clickbait flags", f"{summary_count(summary, 'clickbait', 'Clickbait'):,}", "Clickbait class from its independent model", "↗", "yellow"),
        ("Fake-risk test accuracy", f"{fake_accuracy:.1%}" if fake_accuracy is not None else "Unavailable", "Chronological held-out test set", "✓", "green"),
    ]
    for col, (label, value, description, icon, tone) in zip(st.columns(4), kpis):
        show_kpi_card(col, label, value, description, icon, tone)

    activity = get_prediction_trend()
    chart_col, mix_col = st.columns([1.55, 1])
    with chart_col.container(border=True):
        st.subheader("Prediction activity")
        if activity.empty:
            st.info("Prediction activity will appear here after headlines are analyzed.")
        else:
            activity["model"] = activity["task"].map(
                {"fake": "Fake-news risk", "clickbait": "Clickbait"}
            ).fillna(activity["task"])
            fig = px.area(
                activity,
                x="date",
                y="count",
                color="model",
                color_discrete_map={"Fake-news risk": "#7652ed", "Clickbait": "#42b8c9"},
            )
            fig.update_layout(
                xaxis_title=None,
                yaxis_title="Saved predictions",
                hovermode="x unified",
            )
            st.plotly_chart(
                styled_figure(fig, 300),
                width="stretch",
                alt="Daily saved fake-risk and clickbait predictions over time",
            )

    with mix_col.container(border=True):
        st.subheader("Prediction mix")
        status_summary = summary.groupby("status", as_index=False)["count"].sum()
        if status_summary.empty:
            st.info("Class distribution will appear after the first headline check.")
        else:
            fig = px.pie(
                status_summary,
                names="status",
                values="count",
                hole=0.62,
                color="status",
                color_discrete_map=STATUS_COLORS,
            )
            fig.update_layout(showlegend=True, legend_title=None)
            st.plotly_chart(
                styled_figure(fig, 300),
                width="stretch",
                alt="Share of saved predictions by their model-assigned status",
            )

    with st.container(border=True):
        st.subheader("Recent headline checks")
        recent = get_history(limit=6)
        if recent.empty:
            st.info("No headlines have been analyzed yet.")
        else:
            if not recent.empty and "task" in recent.columns:

                recent["task"] = recent["task"].map(
        {
            "fake_news": "Fake News",
            "clickbait": "Clickbait",
            "news_classification": "News Classification",
        }
    ).fillna(recent["task"])
            st.dataframe(
                recent,
                width="stretch",
                hide_index=True,
                alt="Most recent locally saved headline predictions",
            )

    with st.expander("Model and data notes", icon=":material/info:"):
        st.markdown(
            "- The fake-news risk and clickbait models are independent binary classifiers; their outputs are not combined into a three-class verdict.\n"
            "- Accuracy shown above is from the chronological fake-risk holdout metadata, not live production performance.\n"
            "- Historical prediction shares can shift because of dataset collection effects and are not proof of real-world news drift."
        )
        if clickbait_meta.get("test_metrics", {}).get("accuracy") is not None:
            st.caption(
                f"Clickbait model test accuracy: {clickbait_meta['test_metrics']['accuracy']:.1%}."
            )

elif page == "Headline Analyzer":
    show_page_header(
        "Headline analyzer",
        "Classify headline language; request Gemini features only when needed.",
        "pink",
    )
    st.markdown(
        '<p class="subtle-note">Enter a headline once to run Fake News Classification and Clickbait Detection together. Neither score is a factual verification.</p>',
        unsafe_allow_html=True,
    )
    if "headline_input" not in st.session_state:
        st.session_state["headline_input"] = ""

    def clear_headline():
        st.session_state["headline_input"] = ""

    headline = st.text_area(
        "News headline",
        height=145,
        key="headline_input",
        placeholder="Paste a headline to analyze…",
        help="The models analyze headline text only; they do not inspect the full article.",
    )
    include_ai_explanation = st.checkbox(
        "Add optional AI-powered explanation",
        key="headline_ai_explanation",
        help="Uses Gemini to explain the classifier outputs; it does not verify facts "
        "and may use API quota.",
    )
    include_live_fact_check = st.checkbox(
        "Run optional live fact-check",
        value=False,
        key="headline_live_fact_check",
        help="Uses Gemini with Google Search grounding and may use API quota.",
    )
    st.caption(
        "Both Gemini features are optional and off by default. Classifier results "
        "do not depend on Gemini availability; each Gemini feature uses API quota."
    )
    analyze_col, clear_col = st.columns([1, 1], vertical_alignment="center")
    analyze = analyze_col.button(
        "Analyze headline",
        type="primary",
        icon=":material/auto_awesome:",
        key="analyze_headline",
    )
    clear_col.button(
        "Clear input",
        icon=":material/backspace:",
        on_click=clear_headline,
        key="clear_headline",
    )

    if analyze:
        if not headline.strip():
            st.error("Enter a headline before running analysis.")
        else:
            ml_status = "Not run"
            ai_status = "Not run" if include_ai_explanation else "Not requested"
            fact_check_status = (
                "Not run" if include_live_fact_check else "Not requested"
            )
            try:
                with st.spinner("Running the trained models…"):
                    threshold = st.session_state["prediction_threshold"]
                    results = {
                        "fake": run_prediction("fake", [headline], threshold).iloc[0].to_dict(),
                        "clickbait": run_prediction("clickbait", [headline], threshold).iloc[0].to_dict(),
                    }
                ml_status = "Complete"
                left, right = st.columns(2)
                show_prediction_card(
    left,
    "fake",
    "Fake-news language risk (classifier)",
    results["fake"],
    headline,
)
                show_prediction_card(
    right,
    "clickbait",
    "Clickbait style (classifier)",
    results["clickbait"],
    headline,
)
                st.caption(
                    "Classifier labels and probabilities describe headline language; "
                    "they are not evidence that a claim is true or false."
                )
                if include_ai_explanation:
                    ai_status = show_ai_explanation(
                        headline,
                        {
                            "Fake-news language risk": results["fake"],
                            "Clickbait style": results["clickbait"],
                        },
                    )

                st.divider()
                if include_live_fact_check:
                    st.subheader("Optional live fact-check")
                    try:
                        with st.spinner("Checking current web sources with Gemini…"):
                            fact_report = fact_check_claim(
                                headline,
                                api_key=get_gemini_api_key(),
                            )
                        fact_check_status = "Complete"
                        verdict_label = fact_report.verdict.replace("_", " ").title()
                        if fact_report.verdict == "SUPPORTED":
                            st.success(f"Gemini assessment: {verdict_label}")
                        elif fact_report.verdict == "CONTRADICTED":
                            st.warning(f"Gemini assessment: {verdict_label}")
                        else:
                            st.info(f"Gemini assessment: {verdict_label}")
                        st.text(fact_report.summary)
                        st.caption(
                            "AI-assisted, search-grounded assessment—not a definitive "
                            "determination. Verify the cited sources."
                        )
                        st.caption(f"Checked at {fact_report.checked_at} (UTC).")
                        if fact_report.sources:
                            st.markdown("**Sources**")
                            for source_index, source in enumerate(fact_report.sources):
                                st.link_button(
                                    source.title,
                                    source.url,
                                    key=f"fact_check_source_{source_index}",
                                    width="stretch",
                                )
                        st.download_button(
                            "Download fact-check report",
                            fact_report.to_markdown(),
                            file_name="headline_fact_check.md",
                            mime="text/markdown",
                            key="fact_check_report_md",
                        )
                    except (FactCheckError, ValueError) as exc:
                        fact_check_status = "Unavailable"
                        st.warning(
                            "Live fact-check unavailable; no factual verdict is "
                            f"available: {exc}"
                        )

                st.subheader("Classifier results")
                report = pd.DataFrame(
                    [
                        {
                            "headline": headline,
                            "analysis": "News Classification",
                            "prediction": results["fake"]["status"],
                            "status": results["fake"]["status"],
                            "confidence": results["fake"]["confidence"],
                        },
                        {
                            "headline": headline,
                            "analysis": "Clickbait Detection",
                            "prediction": results["clickbait"]["status"],
                            "status": results["clickbait"]["status"],
                            "confidence": results["clickbait"]["confidence"],
                        },
                    ]
                )
                st.dataframe(
                    report,
                    width="stretch",
                    hide_index=True,
                    alt="Combined language-classifier results for this headline",
                )
                csv_col, pdf_col = st.columns(2)
                csv_col.download_button(
                    "Download classifier results CSV",
                    report.to_csv(index=False).encode("utf-8-sig"),
                    file_name="headline_classifier_results.csv",
                    mime="text/csv",
                    key="combined_report_csv",
                    width="stretch",
                )
                pdf_col.download_button(
                    "Download classifier report PDF",
                    build_prediction_pdf(report, "combined", "Classifier Results").getvalue(),
                    file_name="headline_classifier_results.pdf",
                    mime="application/pdf",
                    key="combined_report_pdf",
                    width="stretch",
                )
            except (ModelNotFoundError, OSError, ValueError, TypeError, sqlite3.Error) as exc:
                st.error(f"Analysis could not be completed: {exc}")
            show_analysis_statuses(ml_status, ai_status, fact_check_status)

elif page == "News Classification":
    show_single_task_analyzer(
        "fake",
        "News classification",
        "Estimate fake-news language risk with the trained fake/real classifier.",
        "purple",
    )

elif page == "Clickbait Detection":
    show_single_task_analyzer(
        "clickbait",
        "Clickbait detection",
        "Estimate clickbait style with the independent trained clickbait classifier.",
        "pink",
    )

elif page == "Batch Analyzer":
    show_page_header(
        "Batch analyzer",
        "Upload a CSV with a headline column, then export model results.",
        "blue",
    )
    st.caption(f"CSV uploads are limited to {config.MAX_UPLOAD_MB} MB.")
    task_label = st.selectbox("Select model", ["Fake News Risk", "Clickbait"])
    task = "fake" if task_label == "Fake News Risk" else "clickbait"
    uploaded = st.file_uploader("Upload CSV", type=["csv"], help="Required column: headline")
    if uploaded:
        try:
            if uploaded.size > config.MAX_UPLOAD_MB * 1024 * 1024:
                st.error(f"The uploaded file exceeds the {config.MAX_UPLOAD_MB} MB limit.")
            else:
                frame = pd.read_csv(uploaded)
                if "headline" not in frame.columns:
                    st.error("The CSV must contain a column named `headline`.")
                else:
                    st.caption(f"{len(frame):,} rows loaded")
                    st.dataframe(
                        frame.head(8),
                        width="stretch",
                        alt="Preview of the uploaded headline dataset",
                    )
                    if st.button(
                        "Run batch prediction",
                        type="primary",
                        icon=":material/play_arrow:",
                        key="run_batch",
                    ):
                        with st.spinner("Predicting headlines…"):
                            result = run_prediction(
                                task,
                                frame["headline"].tolist(),
                                st.session_state["prediction_threshold"],
                            )
                        st.success(f"Analysis complete: {len(result):,} rows")
                        show_results(result, task, "batch")
        except (pd.errors.ParserError, UnicodeDecodeError, OSError, ValueError) as exc:
            st.error(f"The CSV could not be read: {exc}")
        except (ModelNotFoundError, TypeError, sqlite3.Error) as exc:
            st.error(f"Batch prediction could not be completed: {exc}")


elif page == "Data Drift Monitoring":
    drift_dir = config.REPORTS_DIR / "drift"

    summary_file = drift_dir / "isot_drift_summary.json"
    numeric_file = drift_dir / "isot_data_drift_numeric.csv"
    prediction_file = drift_dir / "isot_prediction_drift_by_period.csv"
    concept_file = drift_dir / "isot_concept_performance.csv"
    evidently_file = drift_dir / "evidently_isot.html"

    show_page_header(
        "Data drift monitoring",
        "Historical chronological drift evaluation using the ISOT dataset.",
        "orange",
    )

    # ---------------------------------------------------------
    # Load saved reports
    # ---------------------------------------------------------
    summary = {}

    try:
        if summary_file.exists():
            with open(summary_file, "r", encoding="utf-8") as f:
                summary = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        st.error(f"Could not read drift summary: {exc}")

    numeric = pd.read_csv(numeric_file) if numeric_file.exists() else pd.DataFrame()
    prediction = pd.read_csv(prediction_file) if prediction_file.exists() else pd.DataFrame()
    concept = pd.read_csv(concept_file) if concept_file.exists() else pd.DataFrame()

    if not summary:
        st.warning(
            "Historical drift summary is unavailable. "
            "Run the chronological ISOT drift evaluation first."
        )
    else:
        # -----------------------------------------------------
        # Evaluation overview
        # -----------------------------------------------------
        st.subheader("Historical evaluation overview")

        reference_range = summary.get("reference_range", ["N/A", "N/A"])
        current_range = summary.get("current_range", ["N/A", "N/A"])

        st.caption(
            f"Reference: {reference_range[0]} to {reference_range[1]} "
            f"| Current: {current_range[0]} to {current_range[1]}"
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Reference headlines",
            f"{summary.get('n_reference', 0):,}",
        )
        c2.metric(
            "Current headlines",
            f"{summary.get('n_current', 0):,}",
        )
        c3.metric(
            "Text drift AUC",
            f"{summary.get('text_drift_auc', 0):.3f}",
        )
        c4.metric(
            "Prediction drift PSI",
            f"{summary.get('prediction_drift', {}).get('psi', 0):.3f}",
        )

        st.divider()

        # -----------------------------------------------------
        # Overall drift status
        # -----------------------------------------------------
        st.subheader("Overall drift assessment")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Data drift",
            summary.get("data_drift_status", "Not available"),
            border=True,
        )

        c2.metric(
            "Prediction drift",
            summary.get("prediction_drift", {}).get("status", "Not available"),
            border=True,
        )

        c3.metric(
            "Concept drift",
            summary.get("concept_status", "Not available"),
            border=True,
        )

        st.caption(
            f"Data drift score: "
            f"{summary.get('data_drift_score', 0):.3f}"
        )

        # -----------------------------------------------------
        # Reference vs current prediction distribution
        # -----------------------------------------------------
        st.subheader("Reference vs current prediction distribution")

        pred_drift = summary.get("prediction_drift", {})
        ref_shares = pred_drift.get("shares_reference", {})
        cur_shares = pred_drift.get("shares_current", {})

        if ref_shares and cur_shares:
            comparison = pd.DataFrame({
                "Class": list(ref_shares.keys()),
                "Reference": list(ref_shares.values()),
                "Current": [
                    cur_shares.get(k, 0)
                    for k in ref_shares.keys()
                ],
            })

            comparison_long = comparison.melt(
                id_vars="Class",
                var_name="Period",
                value_name="Share",
            )

            fig = px.bar(
                comparison_long,
                x="Class",
                y="Share",
                color="Period",
                barmode="group",
                text_auto=".1%",
                color_discrete_map={
                    "Reference": "#6366f1",
                    "Current": "#06b6d4",
                },
            )

            fig.update_layout(
                yaxis_title="Prediction share",
                xaxis_title=None,
                yaxis_tickformat=".0%",
            )

            st.plotly_chart(
                styled_figure(fig, 350),
                width="stretch",
            )

            st.dataframe(
                comparison.style.format({
                    "Reference": "{:.2%}",
                    "Current": "{:.2%}",
                }),
                width="stretch",
                hide_index=True,
            )

        st.divider()

        # -----------------------------------------------------
        # Numeric feature drift
        # -----------------------------------------------------
        st.subheader("Numeric feature drift")

        if not numeric.empty:
            if "psi" in numeric.columns and "feature" in numeric.columns:
                fig = px.bar(
                    numeric.sort_values("psi", ascending=False),
                    x="feature",
                    y="psi",
                    color="psi_level" if "psi_level" in numeric.columns else None,
                    text_auto=".3f",
                    title="Population Stability Index by feature",
                )

                fig.add_hline(
                    y=0.10,
                    line_dash="dash",
                    annotation_text="Moderate drift threshold",
                )
                fig.add_hline(
                    y=0.25,
                    line_dash="dot",
                    annotation_text="High drift threshold",
                )

                fig.update_layout(
                    xaxis_title=None,
                    yaxis_title="PSI",
                )

                st.plotly_chart(
                    styled_figure(fig, 380),
                    width="stretch",
                )

            st.dataframe(
                numeric,
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("Numeric feature drift report is unavailable.")

        st.divider()

        # -----------------------------------------------------
        # Monthly prediction drift
        # -----------------------------------------------------
        st.subheader("Monthly prediction drift")

        if not prediction.empty and "period" in prediction.columns:
            share_columns = [
                col for col in prediction.columns
                if col.startswith("share_")
            ]

            if share_columns:
                monthly_long = prediction.melt(
                    id_vars=["period"],
                    value_vars=share_columns,
                    var_name="Class",
                    value_name="Share",
                )

                fig = px.line(
                    monthly_long,
                    x="period",
                    y="Share",
                    color="Class",
                    markers=True,
                    range_y=[0, 1],
                )

                fig.update_layout(
                    xaxis_title=None,
                    yaxis_title="Prediction share",
                )
                fig.update_yaxes(tickformat=".0%")

                st.plotly_chart(
                    styled_figure(fig, 380),
                    width="stretch",
                )

            st.dataframe(
                prediction,
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("Monthly prediction drift report is unavailable.")

        st.divider()

        # -----------------------------------------------------
        # Concept drift / model performance
        # -----------------------------------------------------
        st.subheader("Concept drift and model performance")

        st.caption(
            "These historical metrics use verified labels from the "
            "chronological test dataset."
        )

        if not concept.empty:
            metrics = [
                col for col in [
                    "accuracy",
                    "precision",
                    "recall",
                    "balanced_accuracy",
                    "f1",
                ]
                if col in concept.columns
            ]

            if "period" in concept.columns and metrics:
                performance_long = concept.melt(
                    id_vars=["period"],
                    value_vars=metrics,
                    var_name="Metric",
                    value_name="Score",
                )

                fig = px.line(
                    performance_long,
                    x="period",
                    y="Score",
                    color="Metric",
                    markers=True,
                    range_y=[0, 1],
                )

                fig.update_layout(
                    xaxis_title=None,
                    yaxis_title="Model score",
                )
                fig.update_yaxes(tickformat=".0%")

                st.plotly_chart(
                    styled_figure(fig, 380),
                    width="stretch",
                )

            st.dataframe(
                concept,
                width="stretch",
                hide_index=True,
            )

            degraded = summary.get("concept_degraded_periods", [])

            if degraded:
                st.warning(
                    "F1-based performance degradation detected in: "
                    + ", ".join(degraded)
                )
            else:
                st.success("No F1-based degraded periods were reported.")

            st.info(
                summary.get(
                    "concept_prevalence_warning",
                    "Interpret performance metrics alongside class prevalence."
                )
            )
        else:
            st.info("Concept performance report is unavailable.")

        st.divider()

        # -----------------------------------------------------
        # Baseline information
        # -----------------------------------------------------
        st.subheader("Model baseline")

        b1, b2, b3 = st.columns(3)

        b1.metric(
            "Baseline CV F1",
            f"{summary.get('baseline_cv_f1', 0):.3f}",
        )
        b2.metric(
            "Baseline balanced accuracy",
            f"{summary.get('baseline_cv_balanced_accuracy', 0):.3f}",
        )
        b3.metric(
            "Baseline positive prevalence",
            f"{summary.get('baseline_prevalence', 0):.1%}",
        )

        st.divider()

        # -----------------------------------------------------
        # Download reports
        # -----------------------------------------------------
        st.subheader("Download drift reports")

        d1, d2, d3 = st.columns(3)

        if summary_file.exists():
            d1.download_button(
                "Download JSON summary",
                data=summary_file.read_bytes(),
                file_name="isot_drift_summary.json",
                mime="application/json",
                width="stretch",
            )

        if numeric_file.exists():
            d2.download_button(
                "Download numeric drift",
                data=numeric_file.read_bytes(),
                file_name="isot_data_drift_numeric.csv",
                mime="text/csv",
                width="stretch",
            )

        if prediction_file.exists():
            d3.download_button(
                "Download prediction drift",
                data=prediction_file.read_bytes(),
                file_name="isot_prediction_drift_by_period.csv",
                mime="text/csv",
                width="stretch",
            )

        d4, d5 = st.columns(2)

        if concept_file.exists():
            d4.download_button(
                "Download concept performance",
                data=concept_file.read_bytes(),
                file_name="isot_concept_performance.csv",
                mime="text/csv",
                width="stretch",
            )

        if evidently_file.exists():
            d5.download_button(
                "Download Evidently HTML report",
                data=evidently_file.read_bytes(),
                file_name="evidently_isot.html",
                mime="text/html",
                width="stretch",
            )

        st.warning(
            "Research demonstration: this is historical ISOT dataset "
            "evaluation, not live production monitoring. Dataset collection "
            "effects can create apparent drift. Input drift does not "
            "automatically prove model performance degradation.",
            icon=":material/warning:",
        )


elif page == "Trend Analysis":
    show_page_header(
        "Trend analysis",
        "Explore the real prediction history saved by this dashboard.",
        "blue",
    )
    activity = get_prediction_trend()
    summary = get_prediction_summary()
    if activity.empty:
        st.info("Trend charts will appear after headlines are analyzed.")
    else:
        period = st.selectbox("Time aggregation", ["Daily", "Weekly", "Monthly"])
        period_code = {"Daily": "D", "Weekly": "W", "Monthly": "M"}[period]
        activity["date"] = pd.to_datetime(activity["date"], errors="coerce")
        activity = activity.dropna(subset=["date"])
        activity["period"] = activity["date"].dt.to_period(period_code).astype(str)
        grouped = (
            activity.groupby(["period", "task"], as_index=False)["count"]
            .sum()
            .sort_values("period")
        )
        total = int(summary["count"].sum())
        active_days = activity["date"].dt.date.nunique()
        first_col, second_col, third_col = st.columns(3)
        first_col.metric("Saved predictions", f"{total:,}", border=True)
        second_col.metric("Days with activity", f"{active_days:,}", border=True)
        second_col.caption("Distinct calendar dates with saved predictions")
        third_col.metric("Models represented", f"{activity['task'].nunique():,}", border=True)
        with st.container(border=True):
            st.subheader(f"{period} prediction activity")
            grouped["model"] = grouped["task"].map(
                {"fake": "Fake-news risk", "clickbait": "Clickbait"}
            ).fillna(grouped["task"])
            fig = px.line(
                grouped,
                x="period",
                y="count",
                color="model",
                markers=True,
                color_discrete_map={"Fake-news risk": "#7652ed", "Clickbait": "#42b8c9"},
            )
            fig.update_layout(xaxis_title=None, yaxis_title="Saved predictions")
            st.plotly_chart(
                styled_figure(fig, 350),
                width="stretch",
                alt=f"{period} counts of saved fake-risk and clickbait predictions",
            )
        with st.container(border=True):
            st.subheader("Saved prediction status")
            status_summary = summary.groupby("status", as_index=False)["count"].sum()
            if status_summary.empty:
                st.info("No status totals are available.")
            else:
                fig = px.bar(
                    status_summary,
                    x="status",
                    y="count",
                    color="status",
                    color_discrete_map=STATUS_COLORS,
                )
                fig.update_layout(showlegend=False, xaxis_title=None, yaxis_title="Predictions")
                st.plotly_chart(
                    styled_figure(fig, 280),
                    width="stretch",
                    alt="Counts of saved predictions grouped by model-assigned status",
                )
    st.caption("History is stored locally in the app database; it is not a live news feed.")

elif page == "Dataset Explorer":
    show_page_header(
        "Dataset explorer",
        "Inspect local raw and processed CSV datasets without changing their contents.",
        "purple",
    )
    datasets = available_datasets()
    if not datasets:
        st.info("No CSV datasets are available in the configured data folders.")
    else:
        selected = st.selectbox("Dataset", list(datasets))
        preview_limit = st.slider("Preview rows", 50, 1000, 250, 50)
        selected_path = datasets[selected]
        try:
            frame = load_dataset_preview(str(selected_path), preview_limit)
            size_mb = selected_path.stat().st_size / (1024 * 1024)
            size_col, rows_col, columns_col = st.columns(3)
            size_col.metric("File size", f"{size_mb:.1f} MB", border=True)
            rows_col.metric("Preview rows", f"{len(frame):,}", border=True)
            columns_col.metric("Columns", f"{len(frame.columns):,}", border=True)
            st.caption(
                f"`{selected_path.relative_to(config.BASE_DIR)}` · Showing up to the first {preview_limit:,} rows."
            )
            label_column = next(
                (name for name in ("label", "clickbait", "status") if name in frame.columns),
                None,
            )
            if label_column:
                class_counts = (
                    frame[label_column]
                    .fillna("Missing")
                    .astype(str)
                    .value_counts()
                    .rename_axis("class")
                    .reset_index(name="rows")
                )
                chart_col, detail_col = st.columns([1, 1.5])
                with chart_col.container(border=True):
                    st.subheader("Preview label mix")
                    fig = px.pie(
                        class_counts,
                        names="class",
                        values="rows",
                        hole=0.58,
                        color_discrete_sequence=["#7652ed", "#3d8ef0", "#f06c92", "#f3a94e"],
                    )
                    st.plotly_chart(
                        styled_figure(fig, 270),
                        width="stretch",
                        alt=f"Label proportions among the displayed rows of {selected_path.name}",
                    )
                with detail_col.container(border=True):
                    st.subheader("Dataset preview")
                    st.dataframe(
                        frame,
                        width="stretch",
                        hide_index=True,
                        alt=f"First rows of the {selected_path.name} dataset",
                    )
            else:
                st.dataframe(
                    frame,
                    width="stretch",
                    hide_index=True,
                    alt=f"First rows of the {selected_path.name} dataset",
                )
        except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as exc:
            st.error(f"Dataset preview could not be loaded: {exc}")

elif page == "Prediction History":
    show_page_header(
        "Prediction history",
        "Browse and download locally saved predictions.",
        "green",
    )
    filter_col, limit_col = st.columns([1, 2], vertical_alignment="bottom")
    task_filter = filter_col.selectbox("Filter task", ["All", "fake", "clickbait"])
    limit = limit_col.slider("Maximum records", 50, 2000, 500, 50)
    history = get_history(limit=limit, task=None if task_filter == "All" else task_filter)
    count_col, task_col = st.columns(2)
    count_col.metric("Records displayed", f"{len(history):,}", border=True)
    task_col.metric("Filter", task_filter, border=True)
    if history.empty:
        st.info("No predictions match this filter yet.")
    else:
        st.dataframe(
            history,
            width="stretch",
            hide_index=True,
            alt="Saved headline prediction history",
        )
        st.download_button(
            "Download history CSV",
            history.to_csv(index=False).encode("utf-8-sig"),
            file_name="prediction_history.csv",
            mime="text/csv",
        )


elif page == "Model Performance":
    show_page_header(
        "Model performance",
        "Inspect standard model metrics and historical chronological evaluation.",
        "blue",
    )

    task_label = st.selectbox(
        "Choose model",
        [
            "Fake News Risk (Chronological)",
            "Fake News Risk (Standard)",
            "Clickbait",
        ],
        key="model_performance_selector",
    )

    # ---------------------------------------------------------
    # 1. CHRONOLOGICAL HISTORICAL EVALUATION
    # ---------------------------------------------------------
    if task_label == "Fake News Risk (Chronological)":

        drift_dir = config.REPORTS_DIR / "drift"

        summary_file = drift_dir / "isot_drift_summary.json"
        numeric_file = drift_dir / "isot_data_drift_numeric.csv"
        prediction_file = drift_dir / "isot_prediction_drift_by_period.csv"
        concept_file = drift_dir / "isot_concept_performance.csv"
        evidently_file = drift_dir / "evidently_isot.html"

        st.subheader("ISOT chronological evaluation")
        st.caption(
            "Historical evaluation using chronological training "
            "and test periods. This is not a separate trained model."
        )

        if not summary_file.exists():
            st.error(f"Historical evaluation summary not found: {summary_file}")
        else:
            summary = json.loads(
                summary_file.read_text(encoding="utf-8")
            )

            # Summary metrics
            metric_cols = st.columns(4)

            metric_cols[0].metric(
                "Reference samples",
                f"{summary.get('n_reference', 0):,}",
            )
            metric_cols[1].metric(
                "Current samples",
                f"{summary.get('n_current', 0):,}",
            )
            metric_cols[2].metric(
                "Baseline CV F1",
                f"{summary.get('baseline_cv_f1', 0):.2%}",
            )
            metric_cols[3].metric(
                "Text drift AUC",
                f"{summary.get('text_drift_auc', 0):.3f}",
            )

            st.divider()

            # Historical data drift
            st.subheader("Data drift assessment")

            drift_cols = st.columns(2)

            drift_cols[0].metric(
                "Data drift status",
                summary.get("data_drift_status", "N/A"),
            )
            drift_cols[1].metric(
                "Data drift score",
                f"{summary.get('data_drift_score', 0):.3f}",
            )

            st.write(
                f"**Reference period:** "
                f"{summary.get('reference_range', [])}"
            )
            st.write(
                f"**Current period:** "
                f"{summary.get('current_range', [])}"
            )

            if numeric_file.exists():
                numeric = pd.read_csv(numeric_file)

                if not numeric.empty:
                    st.subheader("Feature-level data drift")

                    if {"feature", "psi"}.issubset(numeric.columns):
                        numeric = numeric.sort_values(
                            "psi", ascending=False
                        )

                        fig = px.bar(
                            numeric,
                            x="feature",
                            y="psi",
                            color="psi_level" if "psi_level" in numeric.columns else None,
                            title="Population Stability Index by feature",
                        )
                        fig.update_layout(
                            xaxis_title="Feature",
                            yaxis_title="PSI",
                        )
                        st.plotly_chart(
                            styled_figure(fig, 350),
                            width="stretch",
                        )

                    st.dataframe(
                        numeric,
                        width="stretch",
                        hide_index=True,
                    )

                    st.download_button(
                        "Download feature drift report",
                        numeric.to_csv(index=False).encode("utf-8-sig"),
                        file_name="isot_data_drift_numeric.csv",
                        mime="text/csv",
                    )
            else:
                st.info("Feature-level drift report is unavailable.")

            st.divider()

            # Prediction distribution drift
            st.subheader("Prediction distribution drift")

            prediction_drift = summary.get("prediction_drift", {})

            prediction_cols = st.columns(2)
            prediction_cols[0].metric(
                "Prediction drift status",
                prediction_drift.get("status", "N/A"),
            )
            prediction_cols[1].metric(
                "Prediction PSI",
                f"{prediction_drift.get('psi', 0):.3f}",
            )

            if prediction_file.exists():
                prediction_df = pd.read_csv(prediction_file)

                if not prediction_df.empty:
                    share_columns = [
                        col for col in prediction_df.columns
                        if col.startswith("share_")
                    ]

                    if "period" in prediction_df.columns and share_columns:
                        fig = px.line(
                            prediction_df,
                            x="period",
                            y=share_columns,
                            markers=True,
                            title="Prediction distribution over time",
                        )
                        fig.update_layout(
                            xaxis_title="Period",
                            yaxis_title="Prediction share",
                            yaxis_tickformat=".0%",
                        )
                        st.plotly_chart(
                            styled_figure(fig, 380),
                            width="stretch",
                        )

                    st.dataframe(
                        prediction_df,
                        width="stretch",
                        hide_index=True,
                    )

                    st.download_button(
                        "Download prediction drift report",
                        prediction_df.to_csv(index=False).encode("utf-8-sig"),
                        file_name="isot_prediction_drift_by_period.csv",
                        mime="text/csv",
                    )
            else:
                st.info("Prediction drift report is unavailable.")

            st.divider()

            # Concept drift / performance over time
            st.subheader("Concept drift and model performance")

            concept_status = summary.get("concept_status", "N/A")
            st.metric("Overall concept assessment", concept_status)

            if concept_file.exists():
                concept = pd.read_csv(concept_file)

                if not concept.empty:
                    performance_columns = [
                        col for col in [
                            "f1",
                            "balanced_accuracy",
                            "accuracy",
                            "precision",
                            "recall",
                        ]
                        if col in concept.columns
                    ]

                    if "period" in concept.columns and performance_columns:
                        fig = px.line(
                            concept,
                            x="period",
                            y=performance_columns,
                            markers=True,
                            title="Historical model performance by period",
                        )
                        fig.update_layout(
                            xaxis_title="Period",
                            yaxis_title="Score",
                            yaxis_tickformat=".0%",
                        )
                        st.plotly_chart(
                            styled_figure(fig, 380),
                            width="stretch",
                        )

                    st.dataframe(
                        concept,
                        width="stretch",
                        hide_index=True,
                    )

                    st.download_button(
                        "Download concept performance report",
                        concept.to_csv(index=False).encode("utf-8-sig"),
                        file_name="isot_concept_performance.csv",
                        mime="text/csv",
                    )
            else:
                st.info("Concept performance report is unavailable.")

            # Prevalence warning
            prevalence_warning = summary.get(
                "concept_prevalence_warning"
            )
            if prevalence_warning:
                st.warning(prevalence_warning)

            # Additional details
            with st.expander("Additional chronological evaluation details"):
                st.json(summary)

                st.write(
                    "**Concept status by metric:**"
                )
                st.json(
                    summary.get("concept_status_by_metric", {})
                )

                st.write(
                    "**Degraded periods:**",
                    summary.get("concept_degraded_periods", []),
                )

                st.write(
                    "**Current headlines seen in training:**",
                    summary.get("current_headlines_seen_in_training", "N/A"),
                )

                if evidently_file.exists():
                    st.success(
                        "Evidently HTML report is available in reports/drift."
                    )
                    st.caption(str(evidently_file))

            st.warning(
                "Research demonstration: these results represent "
                "historical ISOT dataset evaluation, not live production "
                "monitoring. Input drift does not automatically prove "
                "model performance degradation."
            )

    # ---------------------------------------------------------
    # 2. STANDARD FAKE NEWS / CLICKBAIT MODEL PERFORMANCE
    # ---------------------------------------------------------
    else:

        task = "clickbait" if task_label == "Clickbait" else "fake"

        folder = (
            "fake_news_model"
            if task == "fake"
            else "clickbait_model"
        )

        model_dir = config.MODELS_DIR / folder
        path = model_dir / "metadata.json"

        if path.exists():

            meta = json.loads(
                path.read_text(encoding="utf-8")
            )
            metrics = meta.get("test_metrics", {})

            st.subheader(
                meta.get(
                    "model_type",
                    meta.get("model_name", "Model"),
                )
            )

            st.caption(
                f"Feature set: {meta.get('feature_set', 'Not specified')} · "
                f"Protocol: {meta.get('training_protocol', 'test split')}"
            )

            metric_cols = st.columns(4)

            for col, name in zip(
                metric_cols,
                ["accuracy", "precision", "recall", "f1"],
            ):
                value = metrics.get(name)

                col.metric(
                    name.replace("_", " ").title(),
                    f"{value:.2%}" if value is not None else "N/A",
                    border=True,
                )

            if metrics:
                metric_df = pd.DataFrame(
                    {
                        "Metric": list(metrics.keys()),
                        "Score": list(metrics.values()),
                    }
                )

                fig = px.bar(
                    metric_df,
                    x="Metric",
                    y="Score",
                    color="Metric",
                    color_discrete_sequence=[
                        "#8b5cf6",
                        "#06b6d4",
                        "#10b981",
                        "#f59e0b",
                    ],
                    range_y=[0, 1],
                )

                fig.update_layout(
                    showlegend=False,
                    xaxis_title=None,
                    yaxis_title="Test score",
                )
                fig.update_yaxes(tickformat=".0%")

                st.plotly_chart(
                    styled_figure(fig, 330),
                    width="stretch",
                    alt=f"Saved {task_label} held-out test metrics",
                )

            # Model comparison
            comparison_path = model_dir / "model_comparison.csv"

            if comparison_path.exists():
                comparison = pd.read_csv(comparison_path)

                expected = {
                    "model_label",
                    "test_accuracy",
                    "test_precision",
                    "test_recall",
                    "test_f1",
                }

                if expected.issubset(comparison.columns):
                    st.subheader("Model comparison")

                    fig = plot_model_comparison(
                        comparison,
                        metrics=(
                            "accuracy",
                            "precision",
                            "recall",
                            "f1",
                        ),
                        title="Held-out test performance by model",
                    )

                    fig.update_layout(
                        xaxis={"gridcolor": "#E8EDF5"},
                        yaxis={"gridcolor": "#E8EDF5"},
                    )

                    st.plotly_chart(
                        styled_figure(fig, 380),
                        width="stretch",
                    )

                    st.dataframe(
                        comparison,
                        width="stretch",
                        hide_index=True,
                    )
                else:
                    st.info(
                        "Model comparison data does not contain "
                        "the expected metrics."
                    )
            else:
                st.info(
                    "Model comparison data is not available for this model."
                )

            # Confusion matrix
            confusion = meta.get("confusion_matrix")

            if confusion:
                st.subheader("Confusion matrix")

                fig = plot_confusion_matrix(
                    confusion,
                    title="Held-out test confusion matrix",
                )

                st.plotly_chart(
                    styled_figure(fig, 350),
                    width="stretch",
                )

                report = classification_report_from_matrix(
                    confusion
                )

                if not report.empty:
                    st.subheader("Classification report")

                    st.dataframe(
                        report,
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "precision": st.column_config.NumberColumn(
                                format="%.3f"
                            ),
                            "recall": st.column_config.NumberColumn(
                                format="%.3f"
                            ),
                            "f1-score": st.column_config.NumberColumn(
                                format="%.3f"
                            ),
                        },
                    )
            else:
                st.info(
                    "Confusion matrix is not available in this metadata."
                )

            # Additional details
            with st.expander(
                "Additional evaluation details",
                icon=":material/expand_more:",
            ):
                if meta.get("uncertain_summary"):
                    st.json(meta["uncertain_summary"])

                if meta.get("warning"):
                    st.warning(meta["warning"])

                if meta.get("nlp_resource_note"):
                    st.info(meta["nlp_resource_note"])

                limitations = meta.get("limitations", [])

                if limitations:
                    for item in limitations:
                        st.markdown(f"- {item}")

        else:
            st.error(
                f"Model metadata is not available: {path}"
            )


elif page == "Settings":
    show_page_header(
        "Settings",
        "Adjust how low-confidence model scores are presented in this session.",
        "purple",
    )
    st.markdown("#### Prediction confidence")
    st.slider(
        "Confidence threshold for an uncertain result",
        min_value=0.50,
        max_value=0.95,
        step=0.05,
        value=st.session_state["prediction_threshold"],
        key="prediction_threshold_widget",
        on_change=apply_prediction_threshold,
        help="A result is marked Uncertain when its highest class probability is below this value.",
    )
    st.caption(
        f"Current threshold: {st.session_state['prediction_threshold']:.0%}. "
        f"The model metadata default is {config.UNCERTAIN_THRESHOLD:.0%}."
    )
    st.button(
        "Reset to model default",
        icon=":material/restore:",
        on_click=reset_prediction_threshold,
        key="reset_prediction_threshold",
    )
    st.info(
        "This preference applies to headline, single-model, and batch predictions in the current session. "
        "It does not retrain or change either model, and it resets when the session ends."
    )
    with st.container(border=True):
        st.subheader("Data handling")
        st.write(f"Maximum CSV upload: **{config.MAX_UPLOAD_MB} MB**")
        st.write("Prediction records are stored in the local SQLite database.")
        st.write("Dataset explorer previews do not modify source CSV files.")

elif page == "About Project":
    show_page_header(
        "About NewsLens AI",
        "A research dashboard for headline language classification and archived drift analysis.",
        "blue",
    )
    st.warning(
        "This project estimates language patterns. It does not verify facts, inspect article content, or establish whether a story is true.",
        icon=":material/info:",
    )
    fake_meta = model_metadata("fake")
    clickbait_meta = model_metadata("clickbait")
    left, right = st.columns(2)
    with left.container(border=True):
        st.subheader("Fake-news risk model")
        st.write(f"Model: **{fake_meta.get('model_type', fake_meta.get('model_name', 'Unavailable'))}**")
        st.write(f"Feature set: **{fake_meta.get('feature_set', 'Not specified')}**")
        st.write(f"Evaluation protocol: **{fake_meta.get('training_protocol', 'Not specified')}**")
    with right.container(border=True):
        st.subheader("Clickbait model")
        st.write(f"Model: **{clickbait_meta.get('model_type', clickbait_meta.get('model_name', 'Unavailable'))}**")
        st.write(f"Feature set: **{clickbait_meta.get('feature_set', 'Not specified')}**")
        st.write(f"Training data: **{clickbait_meta.get('dataset', {}).get('train_file', 'Not specified')}**")
    st.subheader("How to read the outputs")
    st.markdown(
        "- Fake-news risk and clickbait are independent binary classifiers; their labels are not combined into a single verdict.\n"
        "- Confidence is derived from the model score and may not be calibrated for headlines outside its training data.\n"
        "- Archived drift charts describe historical evaluation data, not current production prevalence."
    )

st.caption(
    "NewsLens AI · Research demonstration · Verify cited sources; assessments are not definitive"
)
