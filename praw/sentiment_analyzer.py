"""
sentiment_analyzer.py
----------------------
Performs sentiment analysis using HuggingFace Transformers.
Uses cardiffnlp/twitter-roberta-base-sentiment-latest — a robust,
lightweight model that runs on CPU without GPU.
"""

import torch
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")

# Model identifier
MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"
LABELS = ["Negative", "Neutral", "Positive"]
LABEL_COLORS = {
    "Positive": "#2ecc71",
    "Neutral":  "#f39c12",
    "Negative": "#e74c3c",
}


class SentimentAnalyzer:
    """
    Wrapper around a HuggingFace transformer model for sentiment analysis.
    Model is loaded once and cached for repeated use.
    """

    def __init__(self, model_name: str = MODEL_NAME):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self._loaded = False

    def load(self):
        """Download and load the model (called lazily)."""
        if self._loaded:
            return
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self.model.eval()
        self._loaded = True

    def _preprocess(self, text: str) -> str:
        """Clean text for the model — handle Reddit-specific tokens."""
        text = text.replace("\n", " ").strip()
        # Replace user mentions and URLs (common in Reddit)
        import re
        text = re.sub(r"u/\w+", "@user", text)
        text = re.sub(r"r/\w+", "r/sub", text)
        text = re.sub(r"http\S+", "http", text)
        return text[:512]  # Truncate to model max length

    def predict_single(self, text: str) -> dict:
        """
        Predict sentiment for a single piece of text.

        Returns:
            dict with keys: label (str), score (float), scores (dict of all labels)
        """
        self.load()
        if not text or not isinstance(text, str):
            return {"label": "Neutral", "score": 1.0, "scores": {"Positive": 0.0, "Neutral": 1.0, "Negative": 0.0}}

        processed = self._preprocess(text)
        inputs = self.tokenizer(processed, return_tensors="pt", truncation=True, max_length=512)

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1).squeeze().numpy()

        # Map model output order to our labels
        id2label = self.model.config.id2label
        scores = {}
        for idx, prob in enumerate(probs):
            raw_label = id2label[idx].capitalize()
            # Normalize label names
            if "pos" in raw_label.lower():
                scores["Positive"] = float(prob)
            elif "neg" in raw_label.lower():
                scores["Negative"] = float(prob)
            else:
                scores["Neutral"] = float(prob)

        best_label = max(scores, key=scores.get)
        return {
            "label": best_label,
            "score": scores[best_label],
            "scores": scores,
        }

    def predict_batch(self, texts: list, batch_size: int = 16, progress_callback=None) -> list:
        """
        Predict sentiment for a list of texts.

        Args:
            texts: List of strings.
            batch_size: Number of texts per inference batch.
            progress_callback: Optional callable(current, total) for progress updates.

        Returns:
            List of result dicts (same format as predict_single).
        """
        self.load()
        results = []
        total = len(texts)

        for i in range(0, total, batch_size):
            batch = texts[i : i + batch_size]
            batch_results = [self.predict_single(t) for t in batch]
            results.extend(batch_results)
            if progress_callback:
                progress_callback(min(i + batch_size, total), total)

        return results

    def analyze_dataframe(self, df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
        """
        Add sentiment columns to a DataFrame.

        Adds: sentiment_label, sentiment_score, pos_score, neu_score, neg_score.
        """
        self.load()
        texts = df[text_col].fillna("").tolist()
        results = self.predict_batch(texts)

        df = df.copy()
        df["sentiment_label"] = [r["label"] for r in results]
        df["sentiment_score"] = [r["score"] for r in results]
        df["pos_score"] = [r["scores"].get("Positive", 0.0) for r in results]
        df["neu_score"] = [r["scores"].get("Neutral", 0.0) for r in results]
        df["neg_score"] = [r["scores"].get("Negative", 0.0) for r in results]
        return df


# Singleton instance — shared across the app session
_analyzer_instance = None


def get_analyzer() -> SentimentAnalyzer:
    """Return (and lazily initialize) the global SentimentAnalyzer."""
    global _analyzer_instance
    if _analyzer_instance is None:
        _analyzer_instance = SentimentAnalyzer()
    return _analyzer_instance
