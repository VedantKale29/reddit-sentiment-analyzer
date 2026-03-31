"""
app.py
------
Reddit Sentiment Analysis — Streamlit Dashboard
Run with:  streamlit run app.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import streamlit as st
import pandas as pd
import time
from pathlib import Path

from reddit_fetcher import fetch_posts, fetch_comments, fetch_subreddit_info
from sentiment_analyzer import get_analyzer
from cache_manager import get_cache
from visualizations import (
    sentiment_donut,
    score_distribution,
    sentiment_over_time,
    upvote_vs_sentiment,
    top_posts_bar,
    make_wordcloud,
    sentiment_heatmap_by_flair,
)
from utils import (
    compute_summary_stats,
    format_number,
    sentiment_emoji,
    sentiment_badge,
    filter_dataframe,
)

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Reddit Sentiment Analyzer",
    page_icon="🔴",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;800&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg:       #0d1117;
    --card:     #161b22;
    --border:   #21262d;
    --text:     #e6edf3;
    --muted:    #8b949e;
    --accent:   #ff4500;
    --pos:      #2ecc71;
    --neu:      #f39c12;
    --neg:      #e74c3c;
}

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
    background: var(--bg);
    color: var(--text);
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: var(--card);
    border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] .block-container { padding-top: 2rem; }

/* Metric cards */
div[data-testid="metric-container"] {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 20px;
}
div[data-testid="metric-container"] label {
    color: var(--muted) !important;
    font-size: 0.75rem !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}
div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
    color: var(--text) !important;
    font-size: 1.8rem !important;
    font-weight: 800;
}

/* Tabs */
button[data-baseweb="tab"] {
    font-family: 'Syne', sans-serif !important;
    font-weight: 600;
    color: var(--muted) !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: var(--accent) !important;
}
div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
    background: var(--accent) !important;
}

/* Headers */
h1, h2, h3 { font-family: 'Syne', sans-serif !important; font-weight: 800; }
h1 { color: var(--text) !important; }
h2 { color: var(--text) !important; font-size: 1.3rem !important; }
h3 { color: var(--muted) !important; font-size: 1rem !important; font-weight: 600 !important; }

/* Buttons */
.stButton > button {
    background: var(--accent);
    color: white;
    border: none;
    border-radius: 8px;
    font-family: 'Syne', sans-serif;
    font-weight: 600;
    transition: all 0.2s;
    width: 100%;
}
.stButton > button:hover {
    background: #ff5722;
    transform: translateY(-1px);
    box-shadow: 0 4px 15px #ff450044;
}

/* Inputs */
.stTextInput input, .stSelectbox select, .stNumberInput input {
    background: var(--bg) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    border-radius: 8px !important;
    font-family: 'JetBrains Mono', monospace !important;
}

/* Progress bar */
.stProgress > div > div { background: var(--accent) !important; }

/* Data tables */
.dataframe { font-family: 'JetBrains Mono', monospace !important; font-size: 0.82rem !important; }

/* Section card */
.section-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 1rem;
}

/* Hero */
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.8rem;
    font-weight: 800;
    line-height: 1.1;
    margin: 0;
}
.hero-sub {
    color: var(--muted);
    font-size: 1rem;
    margin-top: 0.5rem;
}
.reddit-dot { color: var(--accent); }

/* Pill badge */
.pill {
    display: inline-block;
    padding: 2px 12px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.05em;
}
.pill-pos { background: #0d281833; color: var(--pos); border: 1px solid var(--pos)44; }
.pill-neu { background: #2b1d0033; color: var(--neu); border: 1px solid var(--neu)44; }
.pill-neg { background: #2b000033; color: var(--neg); border: 1px solid var(--neg)44; }

/* Divider */
hr { border-color: var(--border) !important; margin: 1.2rem 0; }

/* Expander */
details summary { color: var(--muted) !important; font-size: 0.9rem; }
</style>
""", unsafe_allow_html=True)


# ─── Session state defaults ────────────────────────────────────────────────
if "posts_df" not in st.session_state:
    st.session_state.posts_df = None
if "subreddit_info" not in st.session_state:
    st.session_state.subreddit_info = None
if "last_query" not in st.session_state:
    st.session_state.last_query = {}


# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<p class="hero-title" style="font-size:1.6rem;"><span class="reddit-dot">r/</span>Sentiment</p>', unsafe_allow_html=True)
    st.markdown('<p class="hero-sub" style="font-size:0.8rem;">Powered by RoBERTa · PRAW</p>', unsafe_allow_html=True)

    st.divider()

    st.markdown("### 🔍 Configure Analysis")

    subreddit = st.text_input(
        "Subreddit",
        value="technology",
        placeholder="e.g. python, worldnews, ...",
        help="Enter subreddit name without r/",
    )

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        sort_by = st.selectbox("Sort by", ["hot", "new", "top", "rising"])
    with col_s2:
        limit = st.number_input("# Posts", min_value=10, max_value=100, value=50, step=10)

    if sort_by == "top":
        time_filter = st.select_slider(
            "Time window",
            options=["hour", "day", "week", "month", "year", "all"],
            value="week",
        )
    else:
        time_filter = "week"

    run_btn = st.button("🚀 Run Analysis", use_container_width=True)

    # Demo mode — works without Reddit credentials
    _demo_path = Path(__file__).parent / ".cache" / "demo_posts.parquet"
    demo_btn = st.button("🎭 Load Demo Data", use_container_width=True,
                         help="Load pre-scored demo data (no Reddit creds needed).") if _demo_path.exists() else False
    if not _demo_path.exists():
        st.caption("💡 Run  for offline demo.")

    # Cache controls
    _cache = get_cache()
    _entries = _cache.list_entries()
    _fresh = sum(1 for e in _entries if e["fresh"])
    st.divider()
    if _entries:
        st.markdown("### 🗄️ Cache")
        st.caption(f"{_fresh}/{len(_entries)} entries fresh · {_cache.cache_size_mb} MB")
        if st.button("🗑️ Clear Cache", use_container_width=True):
            _cache.invalidate()
            st.toast("Cache cleared.")
        st.divider()

    st.markdown("### 🎛️ Filters")
    min_upvotes = st.slider("Min upvotes", 0, 5000, 0, step=50)
    sentiment_filter = st.multiselect(
        "Sentiments",
        ["Positive", "Neutral", "Negative"],
        default=["Positive", "Neutral", "Negative"],
    )
    keyword_filter = st.text_input("Keyword search", placeholder="Filter posts by keyword...")

    st.divider()
    st.caption("Reddit Sentiment Analyzer v1.0\nBuilt with Streamlit + HuggingFace")


# ─── Hero Header ─────────────────────────────────────────────────────────────
st.markdown(
    '<p class="hero-title"><span class="reddit-dot">Reddit</span> Sentiment<br>Analyzer</p>',
    unsafe_allow_html=True,
)
st.markdown('<p class="hero-sub">Analyze the emotional pulse of any subreddit using state-of-the-art NLP.</p>', unsafe_allow_html=True)
st.divider()


# ─── Demo data loader ─────────────────────────────────────────────────────────
if demo_btn:
    _demo_path = Path(__file__).parent / ".cache" / "demo_posts.parquet"
    try:
        _demo_df = pd.read_parquet(_demo_path)
        st.session_state.posts_df = _demo_df
        st.session_state.subreddit_info = {
            "name": "demo", "title": "Demo Subreddit",
            "description": "Synthetic data — run scripts/demo_data.py to regenerate.",
            "subscribers": 0, "created_utc": pd.Timestamp.now(), "over18": False,
        }
        st.session_state.last_query = {
            "subreddit": "demo", "sort": "demo", "limit": len(_demo_df),
        }
        st.toast("Demo data loaded! Explore the dashboard below.", icon="🎭")
    except Exception as _e:
        st.error(f"Could not load demo data: {_e}")

# ─── Run Analysis ─────────────────────────────────────────────────────────────
if run_btn:
    _cache = get_cache()
    _cached_df = _cache.get(subreddit, sort_by, int(limit))

    with st.status(f"🔄 Fetching r/{subreddit}...", expanded=True) as status:
        try:
            # 1 — Fetch subreddit metadata
            st.write("📡 Connecting to Reddit API...")
            try:
                info = fetch_subreddit_info(subreddit)
                st.session_state.subreddit_info = info
            except Exception:
                st.session_state.subreddit_info = None

            # 2 — Fetch posts (cache-first)
            if _cached_df is not None:
                st.write(f"⚡ Loaded **{len(_cached_df)}** posts from cache (< 30 min old).")
                df = _cached_df
            else:
                st.write(f"📥 Fetching {limit} posts from r/{subreddit} ({sort_by})...")
                df = fetch_posts(subreddit, limit=int(limit), sort=sort_by, time_filter=time_filter)

                if df.empty:
                    st.error("No posts found. Check the subreddit name.")
                    st.stop()

                st.write(f"✅ Retrieved **{len(df)}** posts.")

                # 3 — Sentiment analysis
                st.write("🤖 Running sentiment analysis (this may take 20–60s)...")
                analyzer = get_analyzer()
                progress_bar = st.progress(0)

                df = analyzer.analyze_dataframe(df, text_col="text")
                progress_bar.progress(1.0)

                # Write to cache
                _cache.set(subreddit, sort_by, int(limit), df)
                st.write("💾 Results cached for 30 minutes.")

            st.session_state.posts_df = df
            st.session_state.last_query = {
                "subreddit": subreddit,
                "sort": sort_by,
                "limit": int(limit),
            }
            status.update(label="✅ Analysis complete!", state="complete")

        except ValueError as e:
            st.error(f"Configuration error: {e}")
            st.info("Please check your `.env` file and Reddit API credentials.")
            st.stop()
        except Exception as e:
            st.error(f"An error occurred: {e}")
            st.stop()


# ─── Main Dashboard ────────────────────────────────────────────────────────
if st.session_state.posts_df is not None:
    raw_df = st.session_state.posts_df
    info   = st.session_state.subreddit_info
    query  = st.session_state.last_query

    # Apply sidebar filters
    df = filter_dataframe(
        raw_df,
        min_score=min_upvotes,
        sentiments=sentiment_filter if sentiment_filter else ["Positive", "Neutral", "Negative"],
        keyword=keyword_filter,
    )

    stats = compute_summary_stats(df)

    # ── Subreddit Info banner ────────────────────────────────────────────
    if info:
        with st.container():
            ic1, ic2, ic3, ic4 = st.columns([3, 1, 1, 1])
            with ic1:
                st.markdown(f"### 🔴 r/{info['name']}")
                st.caption(info.get("description", "")[:180])
            with ic2:
                st.metric("Subscribers", format_number(info.get("subscribers", 0)))
            with ic3:
                st.metric("Posts analysed", stats.get("total", 0))
            with ic4:
                dom = stats.get("dominant_sentiment", "N/A")
                st.metric("Dominant mood", f"{sentiment_emoji(dom)} {dom}")

        st.divider()

    # ── KPI Row ──────────────────────────────────────────────────────────
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("😊 Positive",  f"{stats.get('positive_pct', 0)}%")
    k2.metric("😐 Neutral",   f"{stats.get('neutral_pct', 0)}%")
    k3.metric("😠 Negative",  f"{stats.get('negative_pct', 0)}%")
    k4.metric("⬆️ Avg Upvotes", format_number(stats.get("avg_upvotes", 0)))
    k5.metric("🎯 Avg Confidence", f"{stats.get('avg_confidence', 0):.2%}")

    st.markdown("")

    # ── Tabs ─────────────────────────────────────────────────────────────
    tab_overview, tab_trends, tab_explore, tab_wordcloud, tab_data = st.tabs([
        "📊 Overview", "📈 Trends", "🔬 Explore", "☁️ Word Cloud", "📋 Raw Data"
    ])

    # ── TAB: Overview ────────────────────────────────────────────────────
    with tab_overview:
        col_l, col_r = st.columns([1, 1])

        with col_l:
            st.markdown("#### Sentiment Distribution")
            st.plotly_chart(sentiment_donut(df), use_container_width=True, config={"displayModeBar": False})

        with col_r:
            st.markdown("#### Confidence Score Distribution")
            st.plotly_chart(score_distribution(df), use_container_width=True, config={"displayModeBar": False})

        st.markdown("#### Top Posts by Upvotes")
        if "title" in df.columns:
            st.plotly_chart(top_posts_bar(df), use_container_width=True, config={"displayModeBar": False})

        # Heatmap by flair (optional)
        heatmap_fig = sentiment_heatmap_by_flair(df)
        if heatmap_fig:
            st.markdown("#### Sentiment by Flair")
            st.plotly_chart(heatmap_fig, use_container_width=True, config={"displayModeBar": False})

    # ── TAB: Trends ──────────────────────────────────────────────────────
    with tab_trends:
        st.markdown("#### Sentiment Over Time")
        if df["created_utc"].nunique() > 1:
            st.plotly_chart(sentiment_over_time(df), use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("Not enough temporal spread in the data to show a trend. Try fetching more posts.")

        st.markdown("#### Upvote Score vs Sentiment Confidence")
        st.plotly_chart(upvote_vs_sentiment(df), use_container_width=True, config={"displayModeBar": False})

    # ── TAB: Explore ─────────────────────────────────────────────────────
    with tab_explore:
        st.markdown("#### Post Explorer")

        display_cols = [c for c in ["title", "score", "num_comments", "upvote_ratio",
                                     "sentiment_label", "sentiment_score", "author", "created_utc"]
                        if c in df.columns]
        display_df = df[display_cols].copy()
        display_df["sentiment_score"] = display_df["sentiment_score"].map(lambda x: f"{x:.2%}")

        # Colour-code sentiment column
        def _highlight_sentiment(val):
            c = {"Positive": "#0d2818", "Neutral": "#2b1d00", "Negative": "#2b0000"}.get(val, "")
            return f"background-color: {c}; color: {'#2ecc71' if val=='Positive' else '#f39c12' if val=='Neutral' else '#e74c3c'}"

        styled = display_df.style.applymap(
            _highlight_sentiment,
            subset=["sentiment_label"] if "sentiment_label" in display_df.columns else []
        )

        st.dataframe(styled, use_container_width=True, height=450)

        # Drill-down: view individual post text
        st.divider()
        st.markdown("#### 🔍 Post Deep Dive")
        if "title" in df.columns:
            post_titles = df["title"].str[:80].tolist()
            sel_idx = st.selectbox("Select a post to inspect", range(len(post_titles)),
                                   format_func=lambda i: post_titles[i])
            row = df.iloc[sel_idx]
            cols_d = st.columns([3, 1])
            with cols_d[0]:
                st.markdown(f"**{row.get('title', row.get('body', ''))}**")
                if row.get("selftext"):
                    st.caption(row["selftext"][:600])
            with cols_d[1]:
                lbl = row["sentiment_label"]
                col_map = {"Positive": "#2ecc71", "Neutral": "#f39c12", "Negative": "#e74c3c"}
                st.markdown(
                    f"<div style='text-align:center;padding:12px;background:#161b22;border-radius:12px;'>"
                    f"<div style='font-size:2.5rem;'>{sentiment_emoji(lbl)}</div>"
                    f"<div style='color:{col_map.get(lbl,'#888')};font-weight:800;font-size:1.1rem;'>{lbl}</div>"
                    f"<div style='color:#8b949e;font-size:0.8rem;'>{row['sentiment_score']:.1%} confidence</div>"
                    f"<div style='color:#8b949e;font-size:0.8rem;margin-top:8px;'>⬆️ {format_number(int(row.get('score',0)))} upvotes</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

    # ── TAB: Word Cloud ──────────────────────────────────────────────────
    with tab_wordcloud:
        st.markdown("#### Word Cloud by Sentiment")
        wc_filter = st.radio(
            "Show words from:",
            ["all", "Positive", "Neutral", "Negative"],
            horizontal=True,
        )

        text_col = "title" if "title" in df.columns else "body"
        texts_for_wc = df[df["sentiment_label"] == wc_filter][text_col].tolist() \
            if wc_filter != "all" else df[text_col].tolist()

        if texts_for_wc:
            with st.spinner("Generating word cloud..."):
                wc_img = make_wordcloud(texts_for_wc, sentiment=wc_filter)
            st.image(wc_img, use_container_width=True)
        else:
            st.info("No posts in this sentiment category to build a word cloud.")

    # ── TAB: Raw Data ────────────────────────────────────────────────────
    with tab_data:
        st.markdown(f"#### Raw Data — **{len(df)}** posts")
        st.dataframe(df, use_container_width=True, height=500)

        col_dl1, col_dl2, col_dl3 = st.columns(3)
        with col_dl1:
            csv = df.to_csv(index=False)
            st.download_button(
                "⬇️ Download CSV",
                data=csv,
                file_name=f"reddit_{query.get('subreddit','sub')}_sentiment.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with col_dl2:
            json_data = df.to_json(orient="records", date_format="iso")
            st.download_button(
                "⬇️ Download JSON",
                data=json_data,
                file_name=f"reddit_{query.get('subreddit','sub')}_sentiment.json",
                mime="application/json",
                use_container_width=True,
            )
        with col_dl3:
            try:
                from report_generator import generate_html_report
                from visualizations import sentiment_donut, sentiment_over_time
                html_report = generate_html_report(
                    df,
                    subreddit=query.get("subreddit", "sub"),
                    sort_method=query.get("sort", "hot"),
                    donut_fig=sentiment_donut(df),
                    timeline_fig=sentiment_over_time(df),
                )
                st.download_button(
                    "⬇️ Download HTML Report",
                    data=html_report,
                    file_name=f"reddit_{query.get('subreddit','sub')}_report.html",
                    mime="text/html",
                    use_container_width=True,
                )
            except Exception:
                st.info("Install `kaleido` to embed charts in the HTML report.")

else:
    # ── Empty state ───────────────────────────────────────────────────────
    st.markdown("""
    <div style="text-align:center; padding: 4rem 2rem; color:#8b949e;">
        <div style="font-size:4rem;">🔴</div>
        <h2 style="color:#e6edf3 !important; margin:1rem 0 0.5rem;">Ready to analyse</h2>
        <p style="max-width:420px; margin:0 auto;">
            Enter a subreddit name in the sidebar, choose your options,
            and click <strong style="color:#ff4500;">Run Analysis</strong>.
        </p>
        <p style="margin-top:2rem; font-size:0.8rem;">
            Popular subreddits to try: 
            <code>technology</code> · <code>worldnews</code> · <code>investing</code> · 
            <code>movies</code> · <code>science</code>
        </p>
    </div>
    """, unsafe_allow_html=True)