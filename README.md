# 🔴 Reddit Sentiment Analyzer

A full-stack NLP application that fetches Reddit posts from any subreddit and performs real-time sentiment analysis using a state-of-the-art RoBERTa transformer model — all displayed in a rich, dark-themed Streamlit dashboard.

---

## ✨ Features

| Feature | Details |
|---|---|
| 🤖 **AI Sentiment Engine** | `cardiffnlp/twitter-roberta-base-sentiment-latest` (RoBERTa) |
| 📡 **Live Reddit Data** | Fetches up to 100 posts via PRAW (Reddit's official Python API) |
| 📊 **Rich Dashboard** | Donut charts, violin plots, time-series, scatter plots, word clouds |
| ☁️ **Word Clouds** | Filter by sentiment — see what Positive / Negative posts talk about |
| 📥 **Data Export** | Download results as CSV or JSON |
| 🎛️ **Filters** | Filter posts by min upvotes, sentiment type, or keyword |
| 🎨 **Dark Theme** | Reddit-inspired dark UI with custom CSS |

---

## 📁 Project Structure

```
reddit_sentiment/
├── app.py                    # Main Streamlit app
├── requirements.txt          # Python dependencies
├── pytest.ini                # Test configuration
├── .env.example              # Env variable template
├── .gitignore
├── .streamlit/
│   └── config.toml           # Streamlit theme config
├── src/
│   ├── __init__.py
│   ├── reddit_fetcher.py     # Reddit API integration (PRAW)
│   ├── sentiment_analyzer.py # HuggingFace transformer wrapper
│   ├── visualizations.py     # All Plotly + Matplotlib charts
│   └── utils.py              # Shared helper functions
└── tests/
    ├── test_sentiment.py     # Tests for sentiment module
    └── test_utils.py         # Tests for utils module
```

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/yourname/reddit-sentiment-analyzer.git
cd reddit-sentiment-analyzer

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Get Reddit API Credentials

1. Go to [https://www.reddit.com/prefs/apps](https://www.reddit.com/prefs/apps)
2. Click **"Create App"** → choose **"script"**
3. Fill in any name and `http://localhost:8080` as the redirect URI
4. Copy the **client ID** (below the app name) and the **secret**

### 3. Configure Environment

```bash
cp .env.example .env
```

Edit `.env`:
```
REDDIT_CLIENT_ID=your_actual_client_id
REDDIT_CLIENT_SECRET=your_actual_secret
REDDIT_USER_AGENT=MyApp/1.0 by YourRedditUsername
```

### 4. Run the App

```bash
streamlit run app.py
```

Open your browser at **[http://localhost:8501](http://localhost:8501)**

---

## 🎮 Usage

1. **Enter a subreddit** in the sidebar (e.g. `technology`, `worldnews`, `movies`)
2. Choose **sort method**: hot / new / top / rising
3. Set **number of posts** (10–100)
4. Click **🚀 Run Analysis**
5. Explore the dashboard tabs:
   - **Overview** — distribution charts, top posts
   - **Trends** — sentiment over time, upvote correlation
   - **Explore** — interactive data table + post deep-dive
   - **Word Cloud** — filtered by sentiment
   - **Raw Data** — full table + CSV/JSON download

---

## 🧪 Running Tests

```bash
pytest tests/
```

> **Note:** Running `test_sentiment.py` will download the transformer model (~500 MB) on the first run.

---

## 🧠 Model Details

| Property | Value |
|---|---|
| Model | `cardiffnlp/twitter-roberta-base-sentiment-latest` |
| Architecture | RoBERTa-base (125M parameters) |
| Labels | Positive · Neutral · Negative |
| Input max length | 512 tokens |
| Runtime | CPU-friendly (no GPU required) |
| Source | [HuggingFace Hub](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) |

The model is downloaded automatically from HuggingFace on first run and cached locally.

---

## ⚙️ Configuration

All settings are managed via the `.env` file and the Streamlit sidebar. No code changes needed for typical use.

| Variable | Required | Description |
|---|---|---|
| `REDDIT_CLIENT_ID` | ✅ Yes | Reddit app client ID |
| `REDDIT_CLIENT_SECRET` | ✅ Yes | Reddit app secret |
| `REDDIT_USER_AGENT` | Optional | Identifies your app to Reddit |

---

## 📦 Key Dependencies

| Package | Purpose |
|---|---|
| `streamlit` | Web dashboard framework |
| `praw` | Reddit API client |
| `transformers` | HuggingFace model loading |
| `torch` | ML inference backend |
| `plotly` | Interactive charts |
| `wordcloud` | Word cloud generation |
| `pandas` | Data manipulation |
| `python-dotenv` | Environment variable management |

---

## 🛠️ Extending the Project

### Add Comment Analysis
In `reddit_fetcher.py`, use `fetch_comments(post_id, limit=50)` to pull comments for any post and pass them through `sentiment_analyzer.analyze_dataframe()`.

### Use a Different Model
Change `MODEL_NAME` in `sentiment_analyzer.py` to any HuggingFace classification model.

### Deploy to Streamlit Cloud
1. Push to a GitHub repo
2. Add Reddit credentials to **Streamlit Cloud Secrets** (Settings → Secrets):
   ```toml
   REDDIT_CLIENT_ID = "..."
   REDDIT_CLIENT_SECRET = "..."
   REDDIT_USER_AGENT = "..."
   ```
3. Deploy from [share.streamlit.io](https://share.streamlit.io)

---

## 📄 License

MIT — free to use, modify, and distribute.

---

## 🙏 Credits

- [Cardiff NLP](https://github.com/cardiffnlp) for the RoBERTa sentiment model
- [PRAW](https://praw.readthedocs.io/) for the Reddit API wrapper
- [Streamlit](https://streamlit.io/) for the amazing dashboard framework
