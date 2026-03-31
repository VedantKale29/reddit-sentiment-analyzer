"""
visualizations.py
-----------------
All Plotly + Matplotlib chart builders for the Streamlit dashboard.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import io
from PIL import Image

# ─── Palette ────────────────────────────────────────────────────────────────
COLORS = {
    "Positive": "#2ecc71",
    "Neutral":  "#f39c12",
    "Negative": "#e74c3c",
}
BG       = "#0d1117"
CARD_BG  = "#161b22"
TEXT     = "#e6edf3"
GRID     = "#21262d"
ACCENT   = "#ff4500"   # Reddit orange


def sentiment_donut(df: pd.DataFrame) -> go.Figure:
    """Donut chart of sentiment label distribution."""
    counts = df["sentiment_label"].value_counts()
    labels = counts.index.tolist()
    values = counts.values.tolist()
    colors = [COLORS.get(l, "#888") for l in labels]

    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.6,
            marker=dict(colors=colors, line=dict(color=BG, width=3)),
            textinfo="label+percent",
            textfont=dict(color=TEXT, size=13),
            hovertemplate="<b>%{label}</b><br>Count: %{value}<br>%{percent}<extra></extra>",
        )
    )
    fig.update_layout(
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        font_color=TEXT,
        showlegend=False,
        margin=dict(t=10, b=10, l=10, r=10),
        height=280,
        annotations=[dict(
            text=f"<b>{len(df)}</b><br>posts",
            x=0.5, y=0.5,
            font=dict(size=16, color=TEXT),
            showarrow=False,
        )],
    )
    return fig


def score_distribution(df: pd.DataFrame) -> go.Figure:
    """Violin / box plot of sentiment scores per label."""
    fig = go.Figure()
    for label in ["Positive", "Neutral", "Negative"]:
        subset = df[df["sentiment_label"] == label]["sentiment_score"]
        if subset.empty:
            continue
        fig.add_trace(go.Violin(
            y=subset,
            name=label,
            box_visible=True,
            meanline_visible=True,
            fillcolor=COLORS[label],
            line_color=COLORS[label],
            opacity=0.7,
        ))

    fig.update_layout(
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        font_color=TEXT,
        yaxis=dict(title="Confidence Score", gridcolor=GRID, range=[0, 1]),
        xaxis=dict(gridcolor=GRID),
        showlegend=False,
        margin=dict(t=10, b=10, l=40, r=10),
        height=280,
    )
    return fig


def sentiment_over_time(df: pd.DataFrame) -> go.Figure:
    """Line chart of daily sentiment counts over time."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["created_utc"]).dt.date

    daily = (
        df.groupby(["date", "sentiment_label"])
        .size()
        .reset_index(name="count")
    )

    fig = go.Figure()
    for label in ["Positive", "Neutral", "Negative"]:
        subset = daily[daily["sentiment_label"] == label]
        fig.add_trace(go.Scatter(
            x=subset["date"],
            y=subset["count"],
            name=label,
            mode="lines+markers",
            line=dict(color=COLORS[label], width=2),
            marker=dict(size=6, color=COLORS[label]),
            fill="tozeroy",
            fillcolor=COLORS[label].replace(")", ", 0.1)").replace("rgb", "rgba")
                       if COLORS[label].startswith("rgb") else COLORS[label] + "22",
            hovertemplate=f"<b>{label}</b><br>Date: %{{x}}<br>Count: %{{y}}<extra></extra>",
        ))

    fig.update_layout(
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        font_color=TEXT,
        xaxis=dict(gridcolor=GRID, title="Date"),
        yaxis=dict(gridcolor=GRID, title="Post Count"),
        legend=dict(bgcolor=CARD_BG, bordercolor=GRID, borderwidth=1),
        margin=dict(t=10, b=40, l=50, r=10),
        height=300,
        hovermode="x unified",
    )
    return fig


def upvote_vs_sentiment(df: pd.DataFrame) -> go.Figure:
    """Scatter plot: upvote score vs sentiment confidence, coloured by label."""
    fig = go.Figure()
    for label in ["Positive", "Neutral", "Negative"]:
        subset = df[df["sentiment_label"] == label]
        fig.add_trace(go.Scatter(
            x=subset["score"],
            y=subset["sentiment_score"],
            mode="markers",
            name=label,
            marker=dict(
                color=COLORS[label],
                size=8,
                opacity=0.7,
                line=dict(color=BG, width=0.5),
            ),
            text=subset["title"].str[:80] if "title" in subset.columns else subset["body"].str[:80],
            hovertemplate="<b>%{text}</b><br>Upvotes: %{x}<br>Confidence: %{y:.2f}<extra></extra>",
        ))

    fig.update_layout(
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        font_color=TEXT,
        xaxis=dict(gridcolor=GRID, title="Upvote Score"),
        yaxis=dict(gridcolor=GRID, title="Sentiment Confidence", range=[0, 1]),
        legend=dict(bgcolor=CARD_BG, bordercolor=GRID, borderwidth=1),
        margin=dict(t=10, b=40, l=50, r=10),
        height=300,
    )
    return fig


def top_posts_bar(df: pd.DataFrame, n: int = 10) -> go.Figure:
    """Horizontal bar of top N posts by upvote score."""
    top = df.nlargest(n, "score").copy()
    top["short_title"] = top["title"].str[:55] + "..." if "title" in top.columns else top["body"].str[:55] + "..."
    colors = [COLORS.get(l, "#888") for l in top["sentiment_label"]]

    fig = go.Figure(go.Bar(
        y=top["short_title"],
        x=top["score"],
        orientation="h",
        marker=dict(color=colors, line=dict(color=BG, width=1)),
        hovertemplate="<b>%{y}</b><br>Score: %{x}<extra></extra>",
    ))

    fig.update_layout(
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        font_color=TEXT,
        xaxis=dict(gridcolor=GRID, title="Upvote Score"),
        yaxis=dict(autorange="reversed", tickfont=dict(size=11)),
        margin=dict(t=10, b=40, l=10, r=10),
        height=360,
    )
    return fig


def make_wordcloud(texts: list, sentiment: str = "all") -> Image.Image:
    """
    Generate a word cloud image from a list of texts.
    Returns a PIL Image.
    """
    combined = " ".join(str(t) for t in texts if t)

    # Stopwords to exclude
    stop = {
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
        "of", "with", "by", "from", "this", "that", "it", "is", "are", "was",
        "be", "been", "have", "has", "had", "do", "does", "did", "will", "would",
        "could", "should", "may", "might", "i", "you", "he", "she", "we", "they",
        "my", "your", "his", "her", "our", "their", "not", "no", "so", "if",
        "as", "up", "about", "just", "more", "also", "can", "get", "got",
        "deleted", "removed", "https", "http", "www", "reddit", "com",
    }

    color_map = {
        "Positive": lambda *a, **kw: "#2ecc71",
        "Neutral":  lambda *a, **kw: "#f39c12",
        "Negative": lambda *a, **kw: "#e74c3c",
        "all":      lambda *a, **kw: f"#{np.random.randint(100,256):02x}{np.random.randint(140,220):02x}{np.random.randint(60,180):02x}",
    }

    wc = WordCloud(
        width=900,
        height=400,
        background_color="#161b22",
        stopwords=stop,
        max_words=120,
        color_func=color_map.get(sentiment, color_map["all"]),
        prefer_horizontal=0.85,
        min_font_size=10,
        max_font_size=80,
    ).generate(combined or "no data available")

    buf = io.BytesIO()
    wc.to_image().save(buf, format="PNG")
    buf.seek(0)
    return Image.open(buf)


def sentiment_heatmap_by_flair(df: pd.DataFrame) -> go.Figure:
    """Heatmap of sentiment distribution broken down by post flair."""
    if "flair" not in df.columns or df["flair"].nunique() < 2:
        return None

    pivot = (
        df.groupby(["flair", "sentiment_label"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    flairs = pivot["flair"].tolist()
    z = pivot[["Positive", "Neutral", "Negative"]].values.tolist()

    fig = go.Figure(go.Heatmap(
        z=np.array(z).T,
        x=flairs,
        y=["Positive", "Neutral", "Negative"],
        colorscale=[[0, CARD_BG], [0.5, ACCENT + "88"], [1, ACCENT]],
        text=np.array(z).T,
        texttemplate="%{text}",
        hovertemplate="Flair: %{x}<br>%{y}: %{z}<extra></extra>",
    ))

    fig.update_layout(
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        font_color=TEXT,
        xaxis=dict(title="Post Flair", tickangle=-30),
        yaxis=dict(title=""),
        margin=dict(t=10, b=60, l=80, r=10),
        height=260,
    )
    return fig
