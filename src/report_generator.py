"""
report_generator.py
--------------------
Generates a self-contained HTML summary report from analysis results.
The HTML can be saved to disk, offered as a Streamlit download, or
converted to PDF via weasyprint (optional dependency).
"""

from __future__ import annotations
import base64
import io
import datetime
import pandas as pd
import plotly.graph_objects as go
from jinja2 import Template

from utils import compute_summary_stats, format_number, sentiment_emoji


# ─── HTML Template ────────────────────────────────────────────────────────────
_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Reddit Sentiment Report — r/{{ subreddit }}</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=JetBrains+Mono&display=swap');
  :root {
    --bg:#0d1117; --card:#161b22; --border:#21262d;
    --text:#e6edf3; --muted:#8b949e; --accent:#ff4500;
    --pos:#2ecc71; --neu:#f39c12; --neg:#e74c3c;
  }
  * { box-sizing: border-box; margin:0; padding:0; }
  body { font-family:'Syne',sans-serif; background:var(--bg); color:var(--text);
         padding:2rem; max-width:1000px; margin:0 auto; }
  h1 { font-size:2.4rem; font-weight:800; }
  h1 span { color:var(--accent); }
  h2 { font-size:1.2rem; font-weight:700; color:var(--muted);
       text-transform:uppercase; letter-spacing:.08em; margin:2rem 0 .8rem; }
  .meta { color:var(--muted); font-size:.85rem; margin-top:.4rem; }
  hr { border:none; border-top:1px solid var(--border); margin:1.5rem 0; }

  /* KPI row */
  .kpi-row { display:grid; grid-template-columns:repeat(5,1fr); gap:1rem; margin:1.5rem 0; }
  .kpi { background:var(--card); border:1px solid var(--border);
         border-radius:12px; padding:1.1rem 1.2rem; }
  .kpi-label { font-size:.7rem; text-transform:uppercase; letter-spacing:.08em;
               color:var(--muted); margin-bottom:.4rem; }
  .kpi-value { font-size:1.8rem; font-weight:800; }
  .kpi-value.pos { color:var(--pos); }
  .kpi-value.neu { color:var(--neu); }
  .kpi-value.neg { color:var(--neg); }

  /* Chart img */
  .chart-wrap { background:var(--card); border:1px solid var(--border);
                border-radius:12px; padding:1rem; margin:1rem 0; }
  .chart-wrap img { width:100%; border-radius:8px; }

  /* Table */
  table { width:100%; border-collapse:collapse; font-family:'JetBrains Mono',monospace;
          font-size:.78rem; }
  th { background:var(--card); color:var(--muted); padding:.6rem .8rem;
       text-align:left; border-bottom:1px solid var(--border);
       text-transform:uppercase; letter-spacing:.06em; font-size:.7rem; }
  td { padding:.55rem .8rem; border-bottom:1px solid var(--border); vertical-align:top; }
  tr:last-child td { border-bottom:none; }
  .badge { display:inline-block; padding:1px 9px; border-radius:999px;
           font-size:.72rem; font-weight:700; }
  .badge-pos { background:#0d281844; color:var(--pos); border:1px solid var(--pos)44; }
  .badge-neu { background:#2b1d0044; color:var(--neu); border:1px solid var(--neu)44; }
  .badge-neg { background:#2b000044; color:var(--neg); border:1px solid var(--neg)44; }

  footer { color:var(--muted); font-size:.75rem; margin-top:3rem;
           border-top:1px solid var(--border); padding-top:1rem; }
</style>
</head>
<body>

<h1><span>r/{{ subreddit }}</span> Sentiment Report</h1>
<p class="meta">
  Generated {{ generated_at }} &nbsp;·&nbsp;
  {{ stats.total }} posts analysed &nbsp;·&nbsp;
  Sort: {{ sort_method }}
</p>

<hr>

<h2>📊 Key Metrics</h2>
<div class="kpi-row">
  <div class="kpi">
    <div class="kpi-label">😊 Positive</div>
    <div class="kpi-value pos">{{ stats.positive_pct }}%</div>
  </div>
  <div class="kpi">
    <div class="kpi-label">😐 Neutral</div>
    <div class="kpi-value neu">{{ stats.neutral_pct }}%</div>
  </div>
  <div class="kpi">
    <div class="kpi-label">😠 Negative</div>
    <div class="kpi-value neg">{{ stats.negative_pct }}%</div>
  </div>
  <div class="kpi">
    <div class="kpi-label">Avg Upvotes</div>
    <div class="kpi-value">{{ avg_upvotes }}</div>
  </div>
  <div class="kpi">
    <div class="kpi-label">Dominant Mood</div>
    <div class="kpi-value" style="font-size:1.3rem;">{{ dominant_emoji }} {{ stats.dominant_sentiment }}</div>
  </div>
</div>

{% if donut_b64 %}
<h2>🥧 Sentiment Distribution</h2>
<div class="chart-wrap">
  <img src="data:image/png;base64,{{ donut_b64 }}" alt="Sentiment Donut">
</div>
{% endif %}

{% if timeline_b64 %}
<h2>📈 Sentiment Over Time</h2>
<div class="chart-wrap">
  <img src="data:image/png;base64,{{ timeline_b64 }}" alt="Sentiment Timeline">
</div>
{% endif %}

<h2>🏆 Top {{ top_n }} Posts</h2>
<table>
  <thead>
    <tr>
      <th>#</th>
      <th>Title</th>
      <th>Sentiment</th>
      <th>Upvotes</th>
      <th>Comments</th>
      <th>Confidence</th>
    </tr>
  </thead>
  <tbody>
    {% for row in top_posts %}
    <tr>
      <td>{{ loop.index }}</td>
      <td>{{ row.title[:90] }}{% if row.title|length > 90 %}…{% endif %}</td>
      <td>
        <span class="badge badge-{{ row.badge }}">{{ row.sentiment_label }}</span>
      </td>
      <td>{{ row.score }}</td>
      <td>{{ row.num_comments }}</td>
      <td>{{ "%.1f"|format(row.sentiment_score * 100) }}%</td>
    </tr>
    {% endfor %}
  </tbody>
</table>

<footer>
  Reddit Sentiment Analyzer &nbsp;·&nbsp;
  Model: cardiffnlp/twitter-roberta-base-sentiment-latest &nbsp;·&nbsp;
  {{ generated_at }}
</footer>

</body>
</html>
"""


def _fig_to_b64(fig: go.Figure, width: int = 900, height: int = 350) -> str:
    """Convert a Plotly figure to a base64-encoded PNG string."""
    try:
        img_bytes = fig.to_image(format="png", width=width, height=height, scale=1.5)
        return base64.b64encode(img_bytes).decode("utf-8")
    except Exception:
        return ""


def generate_html_report(
    df: pd.DataFrame,
    subreddit: str,
    sort_method: str = "hot",
    donut_fig: go.Figure | None = None,
    timeline_fig: go.Figure | None = None,
    top_n: int = 20,
) -> str:
    """
    Render an HTML report string from analysis results.

    Args:
        df:           Scored posts DataFrame.
        subreddit:    Subreddit name (for the title).
        sort_method:  How posts were fetched.
        donut_fig:    Optional Plotly donut figure (embedded as PNG).
        timeline_fig: Optional Plotly timeline figure.
        top_n:        How many top posts to include in the table.

    Returns:
        HTML string (self-contained, no external dependencies).
    """
    stats = compute_summary_stats(df)
    top_df = df.nlargest(top_n, "score").copy()

    badge_map = {"Positive": "pos", "Neutral": "neu", "Negative": "neg"}
    top_posts = []
    for _, row in top_df.iterrows():
        top_posts.append({
            "title":           row.get("title", row.get("body", ""))[:120],
            "sentiment_label": row["sentiment_label"],
            "badge":           badge_map.get(row["sentiment_label"], "neu"),
            "score":           int(row.get("score", 0)),
            "num_comments":    int(row.get("num_comments", 0)),
            "sentiment_score": float(row["sentiment_score"]),
        })

    # Embed charts as PNG if kaleido is installed
    donut_b64    = _fig_to_b64(donut_fig)    if donut_fig    else ""
    timeline_b64 = _fig_to_b64(timeline_fig) if timeline_fig else ""

    tmpl = Template(_TEMPLATE)
    return tmpl.render(
        subreddit     = subreddit,
        generated_at  = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        stats         = stats,
        sort_method   = sort_method,
        avg_upvotes   = format_number(stats.get("avg_upvotes", 0)),
        dominant_emoji= sentiment_emoji(stats.get("dominant_sentiment", "")),
        donut_b64     = donut_b64,
        timeline_b64  = timeline_b64,
        top_posts     = top_posts,
        top_n         = top_n,
    )