"""
pages/4_Comment_Analysis.py
----------------------------
Deep-dive into the comment sentiment of any post fetched on the home page.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import streamlit as st
import plotly.graph_objects as go
import pandas as pd

from comment_analyzer import analyze_post_comments, comment_sentiment_timeline, compute_sentiment_shift
from visualizations import make_wordcloud
from utils import format_number, sentiment_emoji

st.set_page_config(
    page_title="Comment Analysis",
    page_icon="💬",
    layout="wide",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;800&family=JetBrains+Mono:wght@400;500&display=swap');
html, body, [class*="css"] { font-family: 'Syne', sans-serif; background:#0d1117; color:#e6edf3; }
section[data-testid="stSidebar"] { background:#161b22; border-right:1px solid #21262d; }
h1,h2,h3 { font-family:'Syne',sans-serif !important; font-weight:800; }
.stButton > button { background:#ff4500; color:white; border:none; border-radius:8px;
    font-family:'Syne',sans-serif; font-weight:600; width:100%; }
.stButton > button:hover { background:#ff5722; transform:translateY(-1px); }
div[data-testid="metric-container"] { background:#161b22; border:1px solid #21262d;
    border-radius:12px; padding:14px 18px; }
.comment-card { background:#161b22; border:1px solid #21262d; border-radius:10px;
    padding:1rem 1.2rem; margin-bottom:.7rem; }
.comment-meta { font-size:.75rem; color:#8b949e; margin-bottom:.4rem; }
.comment-body { font-size:.88rem; line-height:1.6; }
.shift-banner { border-radius:10px; padding:.9rem 1.2rem; margin:1rem 0;
    font-weight:600; font-size:.92rem; }
</style>
""", unsafe_allow_html=True)

BG, CARD, GRID, TEXT = "#0d1117", "#161b22", "#21262d", "#e6edf3"
COLORS = {"Positive": "#2ecc71", "Neutral": "#f39c12", "Negative": "#e74c3c"}

st.markdown("## 💬 Comment Analysis")
st.caption("Drill into comment-level sentiment for any post from your analysis.")
st.divider()

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    comment_limit = st.slider("Max comments to fetch", 20, 200, 100, step=10)
    manual_id = st.text_input(
        "Or enter a Post ID manually",
        placeholder="e.g. 1abc2de",
        help="Find the ID in the Reddit URL: reddit.com/r/sub/comments/<ID>/",
    )
    fetch_btn = st.button("🔍 Analyse Comments", use_container_width=True)
    st.divider()
    st.caption(
        "Go to the Home page first and run a subreddit analysis.\n"
        "Then select a post below, or paste a post ID directly."
    )

# ─── Post selector ───────────────────────────────────────────────────────────
posts_df: pd.DataFrame | None = st.session_state.get("posts_df")
selected_post_id: str | None = None
selected_post_row = None

if manual_id.strip():
    selected_post_id = manual_id.strip()
elif posts_df is not None and not posts_df.empty:
    st.markdown("### 📋 Select a Post from Your Analysis")
    titles  = posts_df["title"].str[:90].tolist()
    sel_idx = st.selectbox(
        "Post",
        range(len(titles)),
        format_func=lambda i: f"{sentiment_emoji(posts_df.iloc[i]['sentiment_label'])}  {titles[i]}",
    )
    selected_post_row = posts_df.iloc[sel_idx]
    selected_post_id  = selected_post_row["id"]

    # Preview card
    with st.expander("📄 Post preview", expanded=False):
        row = selected_post_row
        col_a, col_b = st.columns([3, 1])
        with col_a:
            st.markdown(f"**{row['title']}**")
            if row.get("selftext"):
                st.caption(row["selftext"][:400])
        with col_b:
            lbl = row["sentiment_label"]
            st.markdown(
                f"<div style='text-align:center;padding:10px;background:{CARD};border-radius:10px;'>"
                f"<div style='font-size:2rem;'>{sentiment_emoji(lbl)}</div>"
                f"<div style='color:{COLORS.get(lbl,'#888')};font-weight:700;'>{lbl}</div>"
                f"<div style='color:#8b949e;font-size:.8rem;'>post confidence: {row['sentiment_score']:.1%}</div>"
                f"<div style='color:#8b949e;font-size:.8rem;'>⬆️ {format_number(int(row.get('score',0)))}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
else:
    st.info("👈 Run an analysis on the **Home page** first, or enter a post ID in the sidebar.")

# ─── Fetch & display ─────────────────────────────────────────────────────────
if fetch_btn and selected_post_id:
    with st.spinner(f"Fetching up to {comment_limit} comments…"):
        result = analyze_post_comments(selected_post_id, limit=comment_limit)
        st.session_state["comment_result"]  = result
        st.session_state["comment_post_id"] = selected_post_id
        st.session_state["comment_post_row"] = selected_post_row

if "comment_result" not in st.session_state:
    if selected_post_id:
        st.markdown(
            "<div style='text-align:center;padding:3rem;color:#8b949e;'>"
            "<div style='font-size:2.5rem;'>💬</div>"
            "<p>Click <strong style='color:#ff4500;'>Analyse Comments</strong> in the sidebar.</p>"
            "</div>",
            unsafe_allow_html=True,
        )
    st.stop()

result: dict = st.session_state["comment_result"]
comments_df: pd.DataFrame = result.get("comments_df", pd.DataFrame())
summary: dict = result.get("summary", {})
post_row = st.session_state.get("comment_post_row")

if comments_df.empty:
    st.warning("No comments found for this post. The post may have no comments, or comments may be locked.")
    st.stop()

st.divider()

# ─── KPI row ─────────────────────────────────────────────────────────────────
st.markdown(f"### 💬 {summary.get('total_comments', 0)} Comments Analysed")
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("😊 Positive",   f"{summary.get('positive_pct', 0)}%")
k2.metric("😐 Neutral",    f"{summary.get('neutral_pct', 0)}%")
k3.metric("😠 Negative",   f"{summary.get('negative_pct', 0)}%")
k4.metric("Avg Upvotes",   format_number(int(summary.get("avg_score", 0))))
k5.metric("Dominant",      f"{sentiment_emoji(summary.get('dominant',''))} {summary.get('dominant','')}")

# ─── Sentiment shift banner ───────────────────────────────────────────────────
if post_row is not None:
    shift = compute_sentiment_shift(
        post_row["sentiment_score"],
        post_row["sentiment_label"],
        comments_df,
    )
    direction = shift["direction"]
    banner_colors = {
        "more_positive": ("#2ecc71", "#0d2818"),
        "more_negative": ("#e74c3c", "#2b0000"),
        "aligned":       ("#f39c12", "#2b1d00"),
    }
    fg, bg = banner_colors.get(direction, ("#888", "#222"))
    icons  = {"more_positive": "📈", "more_negative": "📉", "aligned": "↔️"}
    st.markdown(
        f"<div class='shift-banner' style='background:{bg};color:{fg};border:1px solid {fg}33;'>"
        f"{icons.get(direction,'ℹ️')} &nbsp; <strong>Sentiment Shift:</strong> {shift['description']} "
        f"(Δ {shift['delta']:+.3f})"
        f"</div>",
        unsafe_allow_html=True,
    )

st.divider()

# ─── Charts ───────────────────────────────────────────────────────────────────
col_l, col_r = st.columns(2)

with col_l:
    st.markdown("#### Distribution")
    counts = comments_df["sentiment_label"].value_counts()
    fig_d = go.Figure(go.Pie(
        labels=counts.index.tolist(),
        values=counts.values.tolist(),
        hole=0.55,
        marker=dict(colors=[COLORS.get(l, "#888") for l in counts.index],
                    line=dict(color=BG, width=2)),
        textinfo="label+percent",
        textfont=dict(color=TEXT),
    ))
    fig_d.update_layout(
        paper_bgcolor=CARD, plot_bgcolor=CARD, font_color=TEXT,
        showlegend=False, margin=dict(t=10, b=10, l=10, r=10), height=260,
        annotations=[dict(text=f"<b>{len(comments_df)}</b>", x=0.5, y=0.5,
                          font=dict(size=18, color=TEXT), showarrow=False)],
    )
    st.plotly_chart(fig_d, use_container_width=True, config={"displayModeBar": False})

with col_r:
    st.markdown("#### Confidence Distribution")
    fig_box = go.Figure()
    for lbl in ["Positive", "Neutral", "Negative"]:
        sub = comments_df[comments_df["sentiment_label"] == lbl]["sentiment_score"]
        if sub.empty:
            continue
        fig_box.add_trace(go.Violin(
            y=sub, name=lbl,
            box_visible=True, meanline_visible=True,
            fillcolor=COLORS[lbl], line_color=COLORS[lbl], opacity=0.65,
        ))
    fig_box.update_layout(
        paper_bgcolor=CARD, plot_bgcolor=CARD, font_color=TEXT,
        yaxis=dict(gridcolor=GRID, range=[0, 1], title="Confidence"),
        showlegend=False, margin=dict(t=10, b=10, l=40, r=10), height=260,
    )
    st.plotly_chart(fig_box, use_container_width=True, config={"displayModeBar": False})

# ─── Timeline ────────────────────────────────────────────────────────────────
if comments_df["created_utc"].nunique() > 3:
    st.markdown("#### Comment Sentiment Timeline")
    timeline = comment_sentiment_timeline(comments_df)
    fig_t = go.Figure()
    for lbl in ["Positive", "Neutral", "Negative"]:
        sub = timeline[timeline["sentiment_label"] == lbl]
        fig_t.add_trace(go.Scatter(
            x=sub["hour"], y=sub["count"], name=lbl,
            mode="lines+markers",
            line=dict(color=COLORS[lbl], width=2),
            marker=dict(size=5, color=COLORS[lbl]),
        ))
    fig_t.update_layout(
        paper_bgcolor=CARD, plot_bgcolor=CARD, font_color=TEXT,
        xaxis=dict(gridcolor=GRID, title="Time"),
        yaxis=dict(gridcolor=GRID, title="Comment Count"),
        legend=dict(bgcolor=CARD, bordercolor=GRID),
        hovermode="x unified",
        margin=dict(t=10, b=40, l=50, r=10), height=260,
    )
    st.plotly_chart(fig_t, use_container_width=True, config={"displayModeBar": False})

# ─── Word cloud ───────────────────────────────────────────────────────────────
st.markdown("#### Comment Word Cloud")
wc_sent = st.radio("Filter by:", ["all", "Positive", "Neutral", "Negative"], horizontal=True)
wc_texts = (
    comments_df[comments_df["sentiment_label"] == wc_sent]["body"].tolist()
    if wc_sent != "all"
    else comments_df["body"].tolist()
)
if wc_texts:
    wc_img = make_wordcloud(wc_texts, sentiment=wc_sent)
    st.image(wc_img, use_container_width=True)

st.divider()

# ─── Notable comments ────────────────────────────────────────────────────────
st.markdown("#### 🌟 Notable Comments")
tab_pos, tab_neg, tab_top = st.tabs(["Most Positive", "Most Negative", "Highest Upvotes"])

def _comment_card(row: pd.Series):
    lbl   = row["sentiment_label"]
    color = COLORS.get(lbl, "#888")
    score_val = int(row.get("score", 0))
    conf  = float(row.get("sentiment_score", 0))
    body  = str(row.get("body", ""))
    author = str(row.get("author", ""))
    st.markdown(
        f"<div class='comment-card'>"
        f"<div class='comment-meta'>"
        f"u/{author} &nbsp;·&nbsp; ⬆️ {score_val} &nbsp;·&nbsp; "
        f"<span style='color:{color};font-weight:600;'>{lbl} ({conf:.0%})</span>"
        f"</div>"
        f"<div class='comment-body'>{body[:400]}{'…' if len(body)>400 else ''}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

with tab_pos:
    top5_pos = comments_df.nlargest(5, "pos_score")
    for _, r in top5_pos.iterrows():
        _comment_card(r)

with tab_neg:
    top5_neg = comments_df.nlargest(5, "neg_score")
    for _, r in top5_neg.iterrows():
        _comment_card(r)

with tab_top:
    top5_up = comments_df.nlargest(5, "score")
    for _, r in top5_up.iterrows():
        _comment_card(r)

st.divider()

# ─── Full table + download ────────────────────────────────────────────────────
st.markdown("#### 📋 All Comments")
display_cols = [c for c in ["body", "score", "sentiment_label", "sentiment_score", "author", "created_utc"]
                if c in comments_df.columns]
st.dataframe(comments_df[display_cols], use_container_width=True, height=400)

col_d1, col_d2 = st.columns(2)
with col_d1:
    st.download_button(
        "⬇️ Download Comments CSV",
        data=comments_df.to_csv(index=False),
        file_name=f"comments_{st.session_state.get('comment_post_id','post')}.csv",
        mime="text/csv",
        use_container_width=True,
    )
with col_d2:
    st.download_button(
        "⬇️ Download Comments JSON",
        data=comments_df.to_json(orient="records", date_format="iso"),
        file_name=f"comments_{st.session_state.get('comment_post_id','post')}.json",
        mime="application/json",
        use_container_width=True,
    )