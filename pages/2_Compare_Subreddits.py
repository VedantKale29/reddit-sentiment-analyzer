"""
pages/2_Compare_Subreddits.py
------------------------------
Streamlit multi-page app — head-to-head subreddit comparison.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

from competitor_compare import compare_subreddits, sentiment_radar_data
from visualizations import sentiment_over_time, upvote_vs_sentiment

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Compare Subreddits",
    page_icon="⚖️",
    layout="wide",
)

# ─── Shared CSS (same dark theme) ────────────────────────────────────────────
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
</style>
""", unsafe_allow_html=True)

# ─── Header ──────────────────────────────────────────────────────────────────
st.markdown("## ⚖️ Compare Subreddits")
st.caption("Analyse and contrast sentiment across up to 5 communities simultaneously.")
st.divider()

# ─── Sidebar controls ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🔧 Configuration")
    raw_input = st.text_area(
        "Subreddits (one per line)",
        value="technology\nscience\nworldnews",
        height=140,
        help="Enter subreddit names, one per line. Max 5.",
    )
    limit = st.slider("Posts per subreddit", 20, 100, 40, step=10)
    sort  = st.selectbox("Sort method", ["hot", "new", "top"])
    run   = st.button("🚀 Compare Now", use_container_width=True)

    st.divider()
    st.caption("Fetches subreddits in parallel.\nMore subreddits = longer wait.")


# ─── Run ─────────────────────────────────────────────────────────────────────
if run:
    subs = [s.strip().lstrip("r/") for s in raw_input.strip().splitlines() if s.strip()]
    subs = list(dict.fromkeys(subs))[:5]   # deduplicate, cap at 5

    if len(subs) < 2:
        st.warning("Enter at least 2 subreddits to compare.")
        st.stop()

    with st.status(f"Fetching {len(subs)} subreddits…", expanded=True) as status:
        for s in subs:
            st.write(f"📥 r/{s}")
        combined, summary = compare_subreddits(subs, limit=limit, sort=sort)
        status.update(label="✅ Done!", state="complete")

    if combined.empty:
        st.error("Could not fetch data. Check subreddit names and credentials.")
        st.stop()

    st.session_state["compare_combined"] = combined
    st.session_state["compare_summary"]  = summary
    st.session_state["compare_subs"]     = subs


# ─── Dashboard ───────────────────────────────────────────────────────────────
if "compare_combined" in st.session_state:
    combined: pd.DataFrame = st.session_state["compare_combined"]
    summary:  pd.DataFrame = st.session_state["compare_summary"]
    subs:     list         = st.session_state["compare_subs"]

    BG, CARD, GRID, TEXT = "#0d1117", "#161b22", "#21262d", "#e6edf3"
    PALETTE = ["#ff4500", "#2ecc71", "#3498db", "#f39c12", "#9b59b6"]
    sub_colors = {f"r/{s}": PALETTE[i % len(PALETTE)] for i, s in enumerate(subs)}

    # ── Summary table ────────────────────────────────────────────────────────
    st.markdown("### 📋 Summary Table")
    st.dataframe(
        summary.style.background_gradient(
            subset=["😊 Positive %"], cmap="Greens"
        ).background_gradient(
            subset=["😠 Negative %"], cmap="Reds"
        ),
        use_container_width=True,
    )

    st.divider()

    # ── Grouped bar — sentiment breakdown ────────────────────────────────────
    st.markdown("### 📊 Sentiment Breakdown")
    col_bar, col_radar = st.columns([1.4, 1])

    with col_bar:
        fig_bar = go.Figure()
        cats = ["😊 Positive %", "😐 Neutral %", "😠 Negative %"]
        cat_colors = ["#2ecc71", "#f39c12", "#e74c3c"]
        for cat, color in zip(cats, cat_colors):
            fig_bar.add_trace(go.Bar(
                name=cat,
                x=summary["Subreddit"],
                y=summary[cat],
                marker_color=color,
                text=summary[cat].map(lambda v: f"{v:.1f}%"),
                textposition="outside",
            ))
        fig_bar.update_layout(
            barmode="group",
            paper_bgcolor=CARD, plot_bgcolor=CARD, font_color=TEXT,
            yaxis=dict(gridcolor=GRID, title="Percentage"),
            xaxis=dict(gridcolor=GRID),
            legend=dict(bgcolor=CARD, bordercolor=GRID, borderwidth=1),
            margin=dict(t=20, b=20, l=40, r=10), height=340,
        )
        st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})

    with col_radar:
        radar_data = sentiment_radar_data(summary)
        fig_rad = go.Figure()
        for i, trace in enumerate(radar_data):
            fig_rad.add_trace(go.Scatterpolar(
                r=trace["values"],
                theta=trace["categories"],
                fill="toself",
                name=trace["name"],
                line_color=PALETTE[i % len(PALETTE)],
                fillcolor=PALETTE[i % len(PALETTE)] + "22",
            ))
        fig_rad.update_layout(
            polar=dict(
                bgcolor=CARD,
                radialaxis=dict(visible=True, range=[0, 100], gridcolor=GRID, tickfont=dict(color=TEXT)),
                angularaxis=dict(gridcolor=GRID),
            ),
            paper_bgcolor=CARD, font_color=TEXT,
            showlegend=True,
            legend=dict(bgcolor=CARD, bordercolor=GRID, borderwidth=1),
            margin=dict(t=20, b=20, l=20, r=20), height=340,
        )
        st.plotly_chart(fig_rad, use_container_width=True, config={"displayModeBar": False})

    st.divider()

    # ── Avg upvotes comparison ────────────────────────────────────────────────
    st.markdown("### ⬆️ Engagement vs Sentiment")
    col_up, col_box = st.columns(2)

    with col_up:
        fig_up = go.Figure(go.Bar(
            x=summary["Subreddit"],
            y=summary["Avg Upvotes"],
            marker_color=[sub_colors.get(s, "#888") for s in summary["Subreddit"]],
            text=summary["Avg Upvotes"],
            textposition="outside",
        ))
        fig_up.update_layout(
            paper_bgcolor=CARD, plot_bgcolor=CARD, font_color=TEXT,
            yaxis=dict(gridcolor=GRID, title="Avg Upvotes"),
            xaxis=dict(gridcolor=GRID),
            margin=dict(t=20, b=20, l=40, r=10), height=280,
            title=dict(text="Average Upvotes per Subreddit", font=dict(color=TEXT)),
        )
        st.plotly_chart(fig_up, use_container_width=True, config={"displayModeBar": False})

    with col_box:
        fig_conf = go.Figure()
        for sub in subs:
            subset = combined[combined["subreddit"] == sub]["sentiment_score"]
            color  = sub_colors.get(f"r/{sub}", "#888")
            fig_conf.add_trace(go.Box(
                y=subset, name=f"r/{sub}",
                marker_color=color, line_color=color,
                boxmean=True,
            ))
        fig_conf.update_layout(
            paper_bgcolor=CARD, plot_bgcolor=CARD, font_color=TEXT,
            yaxis=dict(gridcolor=GRID, title="Confidence Score", range=[0, 1]),
            margin=dict(t=20, b=20, l=40, r=10), height=280,
            title=dict(text="Model Confidence Distribution", font=dict(color=TEXT)),
            showlegend=False,
        )
        st.plotly_chart(fig_conf, use_container_width=True, config={"displayModeBar": False})

    st.divider()

    # ── Drill-down per subreddit ──────────────────────────────────────────────
    st.markdown("### 🔍 Per-Subreddit Timeline")
    selected_sub = st.selectbox("Pick a subreddit to inspect", subs)
    sub_df = combined[combined["subreddit"] == selected_sub].copy()

    if sub_df["created_utc"].nunique() > 1:
        st.plotly_chart(
            sentiment_over_time(sub_df),
            use_container_width=True,
            config={"displayModeBar": False},
        )
    else:
        st.info("Not enough data points to show a timeline.")

    # ── Download ──────────────────────────────────────────────────────────────
    st.divider()
    st.markdown("### ⬇️ Export")
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        st.download_button(
            "Download Combined CSV",
            data=combined.to_csv(index=False),
            file_name="reddit_comparison.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with col_d2:
        st.download_button(
            "Download Summary CSV",
            data=summary.to_csv(index=False),
            file_name="reddit_comparison_summary.csv",
            mime="text/csv",
            use_container_width=True,
        )

else:
    st.markdown("""
    <div style="text-align:center;padding:4rem;color:#8b949e;">
        <div style="font-size:3.5rem;">⚖️</div>
        <h2 style="color:#e6edf3 !important;">Ready to compare</h2>
        <p>Enter 2–5 subreddit names in the sidebar and click <strong style="color:#ff4500;">Compare Now</strong>.</p>
        <p style="margin-top:1.5rem;font-size:.82rem;">
            Try: <code>technology</code> vs <code>science</code> vs <code>worldnews</code>
        </p>
    </div>
    """, unsafe_allow_html=True)