# 🔴 Reddit Sentiment Analyzer

A production-grade NLP application that fetches live Reddit posts, scores them
with a state-of-the-art RoBERTa transformer, and visualises results in a
rich dark-themed **Streamlit** dashboard.

---

## ✨ Features

| Feature | Details |
|---|---|
| 🤖 **AI Sentiment Engine** | `cardiffnlp/twitter-roberta-base-sentiment-latest` — RoBERTa-base (125M params) |
| 📡 **Live Reddit Data** | PRAW — up to 100 posts per query, hot / new / top / rising |
| 📊 **5-Tab Dashboard** | Donut, violin, scatter, time-series, bar charts + word clouds |
| ⚖️ **Compare Subreddits** | Side-by-side radar + grouped bar for up to 5 communities (parallel fetch) |
| 🧩 **Topic Analysis** | NMF / LDA topic discovery — find themes driving each sentiment |
| 💬 **Comment Analysis** | Comment-level scoring, sentiment-shift detection vs the parent post |
| 🗄️ **Disk Cache** | Parquet-backed 30-min TTL — no redundant API calls or model re-inference |
| 📄 **HTML Report Export** | Self-contained Jinja2 report with KPIs, embedded charts, top-posts table |
| 🎭 **Demo Mode** | Offline synthetic data (no Reddit credentials required to explore) |
| 🖥️ **Batch CLI** | `scripts/batch_analyze.py` — analyse subreddits from the terminal |
| 🐳 **Docker Ready** | `Dockerfile` (model pre-baked) + `docker-compose.yml` |
| 🧪 **95+ Unit Tests** | 8 test modules — sentiment, utils, charts, topics, cache, comments, reports, compare |
| 🎨 **Dark Theme** | Reddit-orange accent · Syne + JetBrains Mono · CSS variables |

---

## 📁 Project Structure

```
reddit_sentiment/
├── app.py                          # Home page — main Streamlit dashboard
├── requirements.txt
├── setup.py                        # pip install -e .
├── pytest.ini
├── Makefile                        # make install / dev / test / docker-up
├── Dockerfile
├── docker-compose.yml
├── CHANGELOG.md
├── .env.example                    # Copy to .env and fill in credentials
├── .gitignore
│
├── .streamlit/
│   ├── config.toml                 # Dark theme
│   └── secrets.toml.example        # For Streamlit Cloud deployment
│
├── pages/
│   ├── 2_Compare_Subreddits.py     # Head-to-head subreddit comparison
│   ├── 3_Topic_Analysis.py         # LDA / NMF topic modeling
│   └── 4_Comment_Analysis.py       # Comment-level deep dive
│
├── src/
│   ├── __init__.py
│   ├── reddit_fetcher.py           # PRAW Reddit API wrapper
│   ├── sentiment_analyzer.py       # HuggingFace RoBERTa inference
│   ├── visualizations.py           # Plotly charts + Matplotlib word clouds
│   ├── utils.py                    # Shared helpers (stats, filters, badges)
│   ├── topic_modeler.py            # LDA / NMF with scikit-learn
│   ├── competitor_compare.py       # Parallel multi-subreddit fetcher
│   ├── report_generator.py         # Jinja2 HTML report builder
│   ├── cache_manager.py            # Parquet-backed disk cache (30-min TTL)
│   └── comment_analyzer.py         # Comment scoring + sentiment shift
│
├── tests/
│   ├── test_sentiment.py           # 10 tests — model predictions
│   ├── test_utils.py               # 14 tests — helper functions
│   ├── test_visualizations.py      # 14 tests — chart builders
│   ├── test_topic_modeler.py       # 13 tests — LDA / NMF output
│   ├── test_cache_manager.py       # 18 tests — cache correctness + TTL
│   ├── test_comment_analyzer.py    # 17 tests — comment scoring
│   ├── test_report_generator.py    # 17 tests — HTML report rendering
│   └── test_competitor_compare.py  # 14 tests — summary stats + radar
│
└── scripts/
    ├── demo_data.py                # Generate synthetic offline demo data
    └── batch_analyze.py            # CLI: analyse subreddits from terminal
```

---

## 🚀 Quick Start

### Option A — Local (recommended)

**1. Clone and install**
```bash
git clone https://github.com/yourname/reddit-sentiment-analyzer.git
cd reddit-sentiment-analyzer
make install          # creates venv + pip install -r requirements.txt
```

**2. Add Reddit credentials**

Get free API keys at [reddit.com/prefs/apps](https://www.reddit.com/prefs/apps)
(Create App → script → any name → `http://localhost:8080` as redirect URI).

```bash
make env              # copies .env.example → .env
# then edit .env and fill in your credentials
```

**.env file:**
```
REDDIT_CLIENT_ID=your_client_id
REDDIT_CLIENT_SECRET=your_client_secret
REDDIT_USER_AGENT=MyApp/1.0 by YourRedditUsername
```

**3. Run**
```bash
make dev              # → http://localhost:8501
```

---

### Option B — Docker

```bash
cp .env.example .env   # fill in credentials
make docker-up         # builds image (model pre-downloaded) + starts container
# Open http://localhost:8501
make docker-down       # stop
```

---

### Option C — No credentials (demo mode)

```bash
make install
# Generate synthetic scored data (downloads model once, ~500 MB)
python scripts/demo_data.py
make dev
# Click "🎭 Load Demo Data" in the sidebar
```

---

## 🖥️ App Pages

| Page | URL | Description |
|---|---|---|
| 🏠 Home | `/` | Main analysis — fetch + score + 5-tab dashboard |
| ⚖️ Compare | `/Compare_Subreddits` | Side-by-side up to 5 communities |
| 🧩 Topics | `/Topic_Analysis` | NMF/LDA themes per sentiment bucket |
| 💬 Comments | `/Comment_Analysis` | Comment-level scoring for any post |

---

## 🧪 Tests

```bash
make test             # all 95+ tests
make test-fast        # skip model-loading tests (much faster)
make test-cov         # with HTML coverage report → htmlcov/index.html
```

---

## 🖥️ Batch CLI

Analyse subreddits from the terminal without opening the browser:

```bash
# Single subreddit, defaults (hot, 50 posts, saves CSV)
python scripts/batch_analyze.py python

# Compare three subreddits — top posts from last month
python scripts/batch_analyze.py python science worldnews \
    --sort top --time month --limit 80

# Print only, no files saved
python scripts/batch_analyze.py technology --print-only

# Save as JSON
python scripts/batch_analyze.py investing --format json --output results/
```

---

## 🚀 Deploy to Streamlit Cloud

1. Push to a public GitHub repo
2. Go to [share.streamlit.io](https://share.streamlit.io) and connect your repo
3. Add secrets via **Settings → Secrets**:
```toml
[reddit]
REDDIT_CLIENT_ID = "your_id"
REDDIT_CLIENT_SECRET = "your_secret"
REDDIT_USER_AGENT = "MyApp/1.0"
```

---

## 🧠 Model Details

| Property | Value |
|---|---|
| Model | `cardiffnlp/twitter-roberta-base-sentiment-latest` |
| Architecture | RoBERTa-base (125M parameters) |
| Labels | Positive · Neutral · Negative |
| Max input | 512 tokens |
| Runtime | CPU-only (no GPU required) |
| First-run download | ~500 MB (auto-cached locally) |
| Source | [HuggingFace Hub](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) |

---

## 🛠️ Makefile Reference

```
make install      Create venv + install dependencies
make env          Copy .env.example → .env
make dev          Start Streamlit dev server
make test         Run all unit tests
make test-fast    Run tests (skip model loading)
make test-cov     Run tests with HTML coverage report
make lint         Check style with flake8
make format       Auto-format with black
make clean        Remove caches, pyc, coverage artifacts
make docker-build Build Docker image
make docker-up    Start with Docker Compose
make docker-down  Stop Docker Compose
make docker-logs  Tail container logs
```

---

## 📦 Tech Stack

| Layer | Libraries |
|---|---|
| Dashboard | `streamlit` |
| Reddit API | `praw` |
| NLP | `transformers`, `torch` |
| Topic modeling | `scikit-learn` (NMF / LDA) |
| Charts | `plotly`, `matplotlib`, `wordcloud` |
| Report | `jinja2` |
| Cache | `pandas` + Parquet (`pyarrow`) |
| Tests | `pytest`, `pytest-cov` |
| Container | Docker + docker-compose |

---

## 📄 License

MIT — free to use, modify, and distribute.

---

## 🙏 Credits

- [Cardiff NLP](https://github.com/cardiffnlp) — RoBERTa sentiment model
- [PRAW](https://praw.readthedocs.io/) — Reddit API wrapper
- [Streamlit](https://streamlit.io/) — Dashboard framework
- [HuggingFace](https://huggingface.co/) — Model hosting