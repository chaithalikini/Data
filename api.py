"""
api.py
------
FastAPI backend for summarization, sentiment, and Hindi TTS.
"""

from fastapi import FastAPI, HTTPException, Query
from utils import (
    get_news, summarize_text, analyze_sentiment,
    extract_topics, text_to_speech_hindi, comparative_analysis
)
import uvicorn

app = FastAPI(title="Company News Analyzer API")


@app.get("/analyze")
def analyze_news(company: str = Query(..., min_length=1),
                 n: int = Query(10, ge=1, le=20)):
    """Perform full pipeline: fetch, summarize, sentiment, keywords, TTS."""
    articles = get_news(company, limit=n)
    if not articles:
        raise HTTPException(status_code=404, detail="No articles found.")

    results = []
    for art in articles:
        text = art.get("Summary") or art.get("Title", "")
        summary = summarize_text(text)
        sentiment = analyze_sentiment(summary)
        topics = extract_topics(summary)

        # ✅ Only include these keys — no Link/Date
        results.append({
            "Title": art["Title"],
            "Summary": summary,
            "Sentiment": sentiment,
            "Topics": topics
        })

    # Comparative and TTS report
    comp = comparative_analysis(results)
    audio = text_to_speech_hindi(
        comp["Hindi Summary"],
        filename=f"{company.replace(' ', '_')}_report.mp3"
    )

    return {
        "Company": company.title(),
        "Articles": results,
        "Comparative Sentiment Score": comp["Comparative Sentiment Score"],
        "Final Sentiment Analysis": comp["Final Sentiment Analysis"],
        "Audio": audio
    }


if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
