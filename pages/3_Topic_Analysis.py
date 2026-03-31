"""
pages/3_Topic_Analysis.py
--------------------------
Streamlit multi-page app — LDA/NMF topic discovery per sentiment bucket.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np

from topic_modeler import fit_lda, topics_per_sentiment, topic_summary_df, dominant_topic_per_doc
from visualizations import make_wordcloud

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Topic Analysis",
    page_icon="🧩",
    layout="wide",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;800&display=swap');
html, body, [class*="css"] { font-family: 'Syne', sans-serif; background:#0d1117; color:#e6edf3; }
section[data-testid="stSidebar"] { background:#161b22; border-right:1px solid #21262d; }
h1,h2,h3 { font-family:'Syne',sans-serif !important; font-weight:800; }
.stButton > button { background:#ff4500; color:white; border:none; border-radius:8px;
    font-family:'Syne',sans-serif; font-weight:600; width:100%; }
.stButton > button:hover { background:#ff5722; transform:translateY(-1px); }
div[data-testid="metric-container"] { background:#161b22; border:1px solid #21262d;
    border-radius:12px; padding:14px 18px; }
.topic-card { background:#161b22; border:1px solid #21262d; border-radius:12px;
    padding:1.1rem 1.3rem; margin-bottom:.8rem; }
.topic-num  { font-size:.7rem; text-transform:uppercase; letter-spacing:.1em; color:#8b949e; }
.topic-words { font-size:.88rem; color:#e6edf3; margin-top:.35rem; line-height:1.7; }
</style>
""", unsafe_allow_html=True)

BG, CARD, GRID, TEXT = "#0d1117", "#161b22", "#21262d", "#e6edf3"
COLORS = {"Positive": "#2ecc71", "Neutral": "#f39c12", "Negative": "#e74c3c"}

st.markdown("## 🧩 Topic Analysis")
st.caption("Discover latent themes driving each sentiment using NMF / LDA decomposition.")
st.divider()

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Topic Settings")
    n_topics   = st.slider("Topics per sentiment", 2, 8, 4)
    n_words    = st.slider("Words per topic", 5, 12, 7)
    method     = st.radio("Algorithm", ["nmf", "lda"], horizontal=True,
                          help="NMF tends to produce sharper, more distinct topics.")
    run_topics = st.button("🔍 Run Topic Model", use_container_width=True)

    st.divider()
    st.caption(
        "Requires posts to be analysed on the main page first.\n"
        "Navigate to the home page and run an analysis, then return here."
    )


# ─── Check for data ──────────────────────────────────────────────────────────
if "posts_df" not in st.session_state or st.session_state.posts_df is None:
    st.info("👈 First run an analysis on the **main page**, then come back here.")
    st.stop()

df: pd.DataFrame = st.session_state.posts_df
text_col = "title" if "title" in df.columns else "body"

if run_topics or "topic_results" not in st.session_state:
    with st.spinner("Fitting topic models…"):
        results = topics_per_sentiment(df, text_col=text_col, n_topics=n_topics)
        st.session_state["topic_results"] = results
        # Also fit an overall model
        all_texts = df[text_col].dropna().tolist()
        overall   = fit_lda(all_texts, n_topics=n_topics + 2, n_words=n_words, method=method)
        st.session_state["topic_overall"] = overall


if "topic_results" not in st.session_state:
    st.stop()

results = st.session_state["topic_results"]
overall = st.session_state["topic_overall"]

# ─── Overall Topics ───────────────────────────────────────────────────────────
st.markdown("### 🌐 Overall Topics (all posts)")
ov_df = topic_summary_df(overall)

fig_ov = go.Figure(go.Bar(
    x=ov_df["Prevalence"].str.rstrip("%").astype(float),
    y=ov_df["Topic"],
    orientation="h",
    text=ov_df["Key Words"],
    textposition="inside",
    marker_color=["#ff4500"] * len(ov_df),
    insidetextfont=dict(color="white", size=11),
))
fig_ov.update_layout(
    paper_bgcolor=CARD, plot_bgcolor=CARD, font_color=TEXT,
    xaxis=dict(gridcolor=GRID, title="Prevalence (%)"),
    yaxis=dict(autorange="reversed"),
    margin=dict(t=10, b=30, l=80, r=20), height=max(200, len(ov_df) * 48),
)
st.plotly_chart(fig_ov, use_container_width=True, config={"displayModeBar": False})

st.divider()

# ─── Topics per Sentiment ─────────────────────────────────────────────────────
st.markdown("### 💬 Topics Broken Down by Sentiment")

tabs = st.tabs([f"{s} ({COLORS[s]})" if s in COLORS else s for s in results.keys()])

for tab, (sentiment, result) in zip(tabs, results.items()):
    with tab:
        color = COLORS.get(sentiment, "#888")
        topics = result["topics"]

        # Topic cards + bar chart side by side
        col_cards, col_bar = st.columns([1, 1.4])

        with col_cards:
            for t in topics:
                st.markdown(
                    f"<div class='topic-card'>"
                    f"<div class='topic-num'>{t['label']} &nbsp;·&nbsp; {t['weight']:.1%} prevalence</div>"
                    f"<div class='topic-words'>"
                    + " &nbsp;·&nbsp; ".join(
                        f"<span style='color:{color};font-weight:600'>{w}</span>"
                        for w in t["words"][:n_words]
                    )
                    + "</div></div>",
                    unsafe_allow_html=True,
                )

        with col_bar:
            t_df = topic_summary_df(result)
            fig_t = go.Figure(go.Bar(
                y=t_df["Topic"],
                x=t_df["Prevalence"].str.rstrip("%").astype(float),
                orientation="h",
                marker_color=color,
                text=t_df["Key Words"],
                textposition="inside",
                insidetextfont=dict(color="white", size=10),
            ))
            fig_t.update_layout(
                paper_bgcolor=CARD, plot_bgcolor=CARD, font_color=TEXT,
                xaxis=dict(gridcolor=GRID, title="Prevalence (%)"),
                yaxis=dict(autorange="reversed"),
                margin=dict(t=10, b=30, l=80, r=20),
                height=max(180, len(topics) * 56),
            )
            st.plotly_chart(fig_t, use_container_width=True, config={"displayModeBar": False})

        # Word cloud for this sentiment
        st.markdown(f"**Word Cloud — {sentiment} posts**")
        sub_texts = df[df["sentiment_label"] == sentiment][text_col].tolist()
        if sub_texts:
            wc_img = make_wordcloud(sub_texts, sentiment=sentiment)
            st.image(wc_img, use_container_width=True)

st.divider()

# ─── Topic × Sentiment heatmap ────────────────────────────────────────────────
st.markdown("### 🗺️ Topic Distribution Heatmap (all posts)")

# Assign dominant topic to each post using the overall model
try:
    from sklearn.feature_extraction.text import CountVectorizer
    import re

    def _clean(t): return re.sub(r"[^a-zA-Z\s]", " ", str(t).lower())

    cleaned_all = [_clean(t) for t in df[text_col].fillna("").tolist()]
    dtm = overall["vectorizer"].transform(cleaned_all)
    doc_topics = overall["model"].transform(dtm)
    df_heat = df.copy()
    df_heat["dominant_topic"] = dominant_topic_per_doc(doc_topics)
    df_heat["topic_label"] = df_heat["dominant_topic"].map(
        lambda i: overall["topics"][i]["label"] if i < len(overall["topics"]) else f"Topic {i+1}"
    )

    pivot = (
        df_heat.groupby(["topic_label", "sentiment_label"])
        .size()
        .unstack(fill_value=0)
    )
    sentiments = [c for c in ["Positive", "Neutral", "Negative"] if c in pivot.columns]
    pivot = pivot[sentiments]

    fig_heat = go.Figure(go.Heatmap(
        z=pivot.values,
        x=pivot.columns.tolist(),
        y=pivot.index.tolist(),
        colorscale=[[0, CARD], [0.5, "#ff450066"], [1, "#ff4500"]],
        text=pivot.values,
        texttemplate="%{text}",
        hovertemplate="Topic: %{y}<br>Sentiment: %{x}<br>Count: %{z}<extra></extra>",
    ))
    fig_heat.update_layout(
        paper_bgcolor=CARD, plot_bgcolor=CARD, font_color=TEXT,
        xaxis=dict(title="Sentiment"),
        yaxis=dict(title="Topic"),
        margin=dict(t=10, b=40, l=100, r=20),
        height=max(220, len(pivot) * 50),
    )
    st.plotly_chart(fig_heat, use_container_width=True, config={"displayModeBar": False})
except Exception as e:
    st.info(f"Heatmap unavailable: {e}")