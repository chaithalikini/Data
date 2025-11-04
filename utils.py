"""
utils.py — Final Clean Version
Handles:
- News fetching
- Summarization
- Sentiment analysis
- Keyword extraction (cleaned)
- Comparative sentiment analysis
- Hindi TTS
"""

import os
import re
import requests
from bs4 import BeautifulSoup
from typing import List, Dict

# Lazy global model caches
_summarizer = None
_sentiment = None
_kw_model = None


# ----------------------------------------------------------
# NEWS FETCHING + CLEANING
# ----------------------------------------------------------
def get_news(company: str, limit: int = 10) -> List[Dict]:
    """Fetches clean English news articles from Google RSS."""
    try:
        q = company.replace(" ", "+")
        url = f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en"
        html = requests.get(url, timeout=10).text
        soup = BeautifulSoup(html, "xml")

        news = []
        for item in soup.find_all("item")[:limit]:
            title = item.title.text.strip()
            desc = BeautifulSoup(item.description.text, "html.parser").text
            # Deep clean
            desc = re.sub(r"http\S+", "", desc)  # remove URLs
            desc = re.sub(r"[^a-zA-Z0-9\s.,'-]", " ", desc)  # keep readable text
            desc = re.sub(r"\s+", " ", desc).strip()

            news.append({"Title": title, "Summary": desc})
        return news
    except Exception as e:
        print("get_news error:", e)
        return []


# ----------------------------------------------------------
# MODEL HELPERS
# ----------------------------------------------------------
def _summarizer_model():
    global _summarizer
    if _summarizer is None:
        from transformers import pipeline
        _summarizer = pipeline("summarization", model="t5-small")
    return _summarizer


def _sentiment_model():
    global _sentiment
    if _sentiment is None:
        from transformers import pipeline
        _sentiment = pipeline("sentiment-analysis",
                              model="distilbert-base-uncased-finetuned-sst-2-english")
    return _sentiment


def _kw_model_loader():
    global _kw_model
    if _kw_model is None:
        from keybert import KeyBERT
        _kw_model = KeyBERT()
    return _kw_model


# ----------------------------------------------------------
# TEXT SUMMARIZATION, SENTIMENT & TOPICS
# ----------------------------------------------------------
def summarize_text(text: str) -> str:
    if not text:
        return ""
    try:
        model = _summarizer_model()
        out = model(text[:1000], max_length=120, min_length=25, do_sample=False)
        return out[0]["summary_text"]
    except Exception:
        return text[:250]


def analyze_sentiment(text: str) -> str:
    if not text:
        return "Neutral"
    try:
        res = _sentiment_model()(text[:512])[0]["label"]
        if "POS" in res:
            return "Positive"
        if "NEG" in res:
            return "Negative"
        return "Neutral"
    except Exception:
        return "Neutral"


def extract_topics(text: str) -> List[str]:
    """Extracts clean, human-readable topics."""
    try:
        kw = _kw_model_loader().extract_keywords(text, top_n=3)
        clean_kw = []
        for k, _ in kw:
            if not re.match(r'^(href|rss|http|cbm|ol|amp|www)', k.lower()) and len(k) > 2:
                clean_kw.append(k.title())
        return clean_kw
    except Exception:
        return []


# ----------------------------------------------------------
# COMPARATIVE + FINAL INSIGHT
# ----------------------------------------------------------
def comparative_analysis(articles: List[Dict]) -> Dict:
    sentiment_dist = {"Positive": 0, "Negative": 0, "Neutral": 0}
    for a in articles:
        sentiment_dist[a["Sentiment"]] += 1

    topics = [set(a["Topics"]) for a in articles if a.get("Topics")]
    common = set.intersection(*topics) if topics else set()
    unique = [list(t - common) for t in topics]

    coverage = []
    for i in range(min(2, len(articles) - 1)):
        coverage.append({
            "Comparison": f"Article {i+1} highlights {articles[i]['Title']}, while Article {i+2} discusses different aspects.",
            "Impact": "These reports emphasize varied focus areas of the company."
        })

    # English + Hindi final insight
    if sentiment_dist["Positive"] > sentiment_dist["Negative"]:
        final_eng = "The company’s latest news coverage is mostly positive. Potential stock growth expected."
    elif sentiment_dist["Negative"] > sentiment_dist["Positive"]:
        final_eng = "The company’s recent news coverage appears negative, indicating possible market or operational challenges."
    else:
        final_eng = "The company’s overall coverage seems balanced with both positive and negative insights."

    final_hi = (f"कुल {len(articles)} समाचारों का विश्लेषण किया गया। "
                f"सकारात्मक {sentiment_dist['Positive']}, "
                f"नकारात्मक {sentiment_dist['Negative']}, "
                f"तटस्थ {sentiment_dist['Neutral']}।")

    return {
        "Comparative Sentiment Score": {
            "Sentiment Distribution": sentiment_dist,
            "Coverage Differences": coverage,
            "Topic Overlap": {
                "Common Topics": list(common),
                "Unique Topics in Article 1": unique[0] if unique else [],
                "Unique Topics in Article 2": unique[1] if len(unique) > 1 else []
            }
        },
        "Final Sentiment Analysis": final_eng,
        "Hindi Summary": final_hi
    }


# ----------------------------------------------------------
# TTS
# ----------------------------------------------------------
def text_to_speech_hindi(text: str, filename: str = "report.mp3") -> str:
    from gtts import gTTS
    os.makedirs("outputs/audio", exist_ok=True)
    path = os.path.join("outputs/audio", filename)
    try:
        gTTS(text, lang="hi").save(path)
    except Exception as e:
        print("TTS error:", e)
    return path
