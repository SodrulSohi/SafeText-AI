

import html
import os
import re
import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from preprocess import LABEL_NAMES, clean_text

MODEL_PATH = "safetext_model.joblib"

st.set_page_config(
    page_title="SafeText AI | Threat Scanner",
    page_icon="🛡️",
    layout="centered",
)

# ------------------------------------------------------------------
# Cybersecurity Dark Theme Styling
# ------------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top right, #0f172a 0%, #070b14 60%, #05080f 100%);
        color: #e2e8f0;
    }
    header[data-testid="stHeader"] {
        background: transparent !important;
    }
    .stTextArea label, .stTextArea label p {
        color: #e2e8f0 !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
    }
    .stTextArea textarea::placeholder {
        color: #94a3b8 !important;
        opacity: 1 !important;
    }
    .cyber-header {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.95), rgba(30, 41, 59, 0.85));
        border: 1px solid rgba(34, 211, 238, 0.28);
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 8px 30px rgba(0, 0, 0, 0.45);
    }
    .cyber-badge {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #22d3ee;
        background: rgba(34, 211, 238, 0.12);
        border: 1px solid rgba(34, 211, 238, 0.35);
        border-radius: 999px;
        padding: 0.2rem 0.7rem;
        margin-bottom: 0.5rem;
    }
    .cyber-title {
        font-size: 1.75rem;
        font-weight: 800;
        color: #f8fafc;
        margin: 0;
    }
    .cyber-subtitle {
        font-size: 0.92rem;
        color: #94a3b8;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    .result-card {
        background: rgba(15, 23, 42, 0.9);
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        margin-top: 1rem;
        margin-bottom: 1rem;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.45);
    }
    .gauge-track {
        width: 100%;
        height: 12px;
        background: #1e293b;
        border-radius: 999px;
        overflow: hidden;
        margin: 0.6rem 0 0.35rem 0;
        border: 1px solid #334155;
    }
    .gauge-fill {
        height: 100%;
        border-radius: 999px;
        transition: width 0.4s ease;
    }
    .token-pill {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        margin: 0.2rem 0.3rem 0.2rem 0;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        font-family: monospace;
    }
    .stTextArea textarea {
        background-color: #0f172a !important;
        color: #f1f5f9 !important;
        border: 1px solid #334155 !important;
        border-radius: 10px !important;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #06b6d4, #2563eb);
        border: none;
        color: #ffffff;
        font-weight: 700;
        border-radius: 10px;
        padding: 0.5rem 1.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="cyber-header">
        <div class="cyber-badge">SafeText AI</div>
        <h1 class="cyber-title">🛡️ SMS Spam &amp; Phishing Detector</h1>
        <p class="cyber-subtitle">
            Paste any suspicious SMS below to check whether it is safe, promotional spam,
            or a phishing attempt&mdash;and see which words triggered the alert.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    """Load the saved scikit-learn Pipeline once and cache it."""
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


def get_trigger_tokens(pipeline, cleaned_text: str, pred_label: int, top_k: int = 6):
    
    vectorizer = pipeline.named_steps.get("vectorizer")
    clf = pipeline.named_steps.get("clf")
    if vectorizer is None or clf is None:
        return []

    vocab = vectorizer.vocabulary_
    tokens = list(dict.fromkeys(cleaned_text.split()))  # preserve order, unique
    scored = []

    if hasattr(clf, "feature_log_prob_"):
        log_probs = clf.feature_log_prob_
        other_classes = [c for c in range(log_probs.shape[0]) if c != pred_label]
        for tok in tokens:
            idx = vocab.get(tok)
            if idx is not None:
                # Log-likelihood margin over the strongest competing class
                margin = float(log_probs[pred_label, idx] - np.max(log_probs[other_classes, idx]))
                if margin > 0:
                    scored.append((tok, margin))
    elif hasattr(clf, "coef_"):
        coef = clf.coef_[pred_label] if clf.coef_.shape[0] > 1 else clf.coef_[0]
        for tok in tokens:
            idx = vocab.get(tok)
            if idx is not None and coef[idx] > 0:
                scored.append((tok, float(coef[idx])))

    scored.sort(key=lambda x: x[1], reverse=True)
    return [tok for tok, _ in scored[:top_k]]


def highlight_message(raw_text: str, trigger_tokens: list, color_bg: str, color_border: str) -> str:
    """Highlight matched trigger tokens inside the original message safely."""
    escaped = html.escape(raw_text)
    if not trigger_tokens:
        return escaped

    pattern = r"\b(" + "|".join(re.escape(tok) for tok in trigger_tokens) + r")\b"
    return re.sub(
        pattern,
        lambda m: (
            f'<span style="background:{color_bg}; border:1px solid {color_border}; '
            f'padding:0.05rem 0.3rem; border-radius:5px; font-weight:700;">{m.group(1)}</span>'
        ),
        escaped,
        flags=re.IGNORECASE,
    )


model = load_model()
if model is None:
    st.error(
        f"Trained model `{MODEL_PATH}` not found. Please run `python train.py` first."
    )
    st.stop()

user_message = st.text_area(
    "Paste an SMS message to inspect:",
    height=130,
    placeholder="e.g., Urgent: Your bank account is suspended. Verify your PIN at http://bit.ly/...",
)

if st.button("Check", type="primary"):
    if not user_message.strip():
        st.warning("Please enter an SMS message before clicking Check.")
    else:
        cleaned = clean_text(user_message)
        if not cleaned:
            st.warning(
                "Message contains only stop words or punctuation after cleaning; "
                "cannot classify reliably."
            )
        else:
            pred_label = int(model.predict([cleaned])[0])
            probs = model.predict_proba([cleaned])[0]
            p_ham, p_spam, p_phish = float(probs[0]), float(probs[1]), float(probs[2])
            threat_score = (1.0 - p_ham) * 100.0

            # Theme palette per predicted class
            theme = {
                0: {
                    "title": "SAFE // HAM (Legitimate)",
                    "accent": "#10b981",
                    "bg": "rgba(16, 185, 129, 0.14)",
                    "border": "rgba(16, 185, 129, 0.45)",
                },
                1: {
                    "title": "WARNING // SPAM",
                    "accent": "#f59e0b",
                    "bg": "rgba(245, 158, 11, 0.16)",
                    "border": "rgba(245, 158, 11, 0.5)",
                },
                2: {
                    "title": "HIGH RISK // PHISHING",
                    "accent": "#ef4444",
                    "bg": "rgba(239, 68, 68, 0.16)",
                    "border": "rgba(239, 68, 68, 0.55)",
                },
            }[pred_label]

            # 1. Sleek Dark Result Card + Risk Gauge
            st.markdown(
                f"""
                <div class="result-card" style="border: 1px solid {theme['border']};">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <span style="font-size:1.15rem; font-weight:800; color:{theme['accent']};">
                            {theme['title']}
                        </span>
                        <span style="font-size:0.95rem; font-weight:700; color:#cbd5e1;">
                            Threat Score: {threat_score:.1f}%
                        </span>
                    </div>
                    <div class="gauge-track">
                        <div class="gauge-fill" style="width:{min(max(threat_score, 2), 100):.1f}%; background:{theme['accent']};"></div>
                    </div>
                    <div style="font-size:0.82rem; color:#94a3b8;">
                        Confidence — Ham: <strong>{p_ham:.1%}</strong> &nbsp;|&nbsp;
                        Spam: <strong>{p_spam:.1%}</strong> &nbsp;|&nbsp;
                        Phishing: <strong>{p_phish:.1%}</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # 2. Visual Probability Bar Chart for the 3 Classes
            prob_df = pd.DataFrame(
                {
                    "Class": ["Ham", "Spam", "Phishing"],
                    "Probability": [p_ham, p_spam, p_phish],
                }
            )
            chart = (
                alt.Chart(prob_df)
                .mark_bar(cornerRadiusEnd=6, size=28)
                .encode(
                    x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", title="Probability", labelColor="#cbd5e1", titleColor="#94a3b8")),
                    y=alt.Y("Class:N", sort=["Ham", "Spam", "Phishing"], axis=alt.Axis(title=None, labelColor="#f1f5f9")),
                    color=alt.Color(
                        "Class:N",
                        scale=alt.Scale(
                            domain=["Ham", "Spam", "Phishing"],
                            range=["#10b981", "#f59e0b", "#ef4444"],
                        ),
                        legend=None,
                    ),
                    tooltip=["Class", alt.Tooltip("Probability:Q", format=".2%")],
                )
                .properties(height=150, background="transparent")
                .configure_view(strokeWidth=0)
                .configure_axis(gridColor="#1e293b", domainColor="#334155")
            )
            st.altair_chart(chart, use_container_width=True)

            # 3. Highlighted Trigger Words
            triggers = get_trigger_tokens(model, cleaned, pred_label)
            if triggers:
                pills = "".join(
                    f'<span class="token-pill" style="background:{theme["bg"]}; color:{theme["accent"]}; border:1px solid {theme["border"]};">{html.escape(tok)}</span>'
                    for tok in triggers
                )
                highlighted_html = highlight_message(
                    user_message, triggers, theme["bg"], theme["border"]
                )
                st.markdown(
                    f"""
                    <div class="result-card" style="border: 1px solid #334155;">
                        <div style="font-size:0.85rem; font-weight:700; color:#cbd5e1; margin-bottom:0.45rem;">
                            Top Trigger Words Influencing "{LABEL_NAMES[pred_label]}"
                        </div>
                        <div style="margin-bottom:0.75rem;">{pills}</div>
                        <div style="font-size:0.9rem; line-height:1.55; color:#e2e8f0; background:#0b1120; padding:0.75rem; border-radius:8px; border:1px solid #1e293b;">
                            {highlighted_html}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
