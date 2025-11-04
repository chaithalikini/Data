"""
Streamlit frontend for viewing the analyzed news report.
"""

import os
import requests
import streamlit as st

st.set_page_config(page_title="News Analyzer + Hindi Voice", layout="wide")
st.title("📰 Company News Analyzer")
st.markdown("Summarizes, analyses sentiment, and generates Hindi audio report.")

API_BASE = os.environ.get("API_URL", "http://127.0.0.1:8000")

company = st.text_input("Enter company name:")
n_articles = st.slider("Number of articles", 5, 15, 10)

if st.button("Analyze"):
    if not company.strip():
        st.warning("Please enter a valid company name.")
    else:
        with st.spinner("Fetching and analyzing..."):
            try:
                res = requests.get(
                    f"{API_BASE}/analyze",
                    params={"company": company, "n": n_articles},
                    timeout=180
                )
                res.raise_for_status()
                data = res.json()
            except Exception as e:
                st.error(f"Backend connection failed: {e}")
                st.stop()

        # Display Company Summary
        st.subheader(f"📊 Sentiment Analysis for {data['Company']}")
        st.write("### 🧩 Articles Summary")
        for art in data["Articles"]:
            st.markdown(f"**🗞️ {art['Title']}**")
            st.write(f"**Summary:** {art['Summary']}")
            st.write(f"**Sentiment:** {art['Sentiment']}")
            st.write(f"**Topics:** {', '.join(art['Topics'])}")
            st.markdown("---")

        st.write("### ⚖️ Comparative Sentiment Score")
        st.json(data["Comparative Sentiment Score"])

        st.write("### 🧠 Final Sentiment Analysis")
        st.success(data["Final Sentiment Analysis"])

        st.audio(data["Audio"])
