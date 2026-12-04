
import re
import streamlit as st
import joblib
import pandas as pd

st.set_page_config(page_title="Financial News Sentiment Classifier", page_icon="📈")
st.title("📈 Financial News Sentiment Classifier")
st.write("Enter financial news or a tweet to classify its sentiment.")

@st.cache_resource
def load_artifacts():
    model = joblib.load("best_sentiment_model.joblib")
    vectorizer = joblib.load("tfidf_vectorizer.joblib")
    return model, vectorizer

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"https?://\\S+|www\\.\\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"@\\w+", " ", text)
    text = text.replace("#", "")
    text = re.sub(r"[^a-z0-9\\s$%.+-]", " ", text)
    text = re.sub(r"\\s+", " ", text).strip()
    return text

model, vectorizer = load_artifacts()
user_text = st.text_area(
    "Enter financial text:",
    placeholder="Example: The company reported record profits this quarter."
)

if st.button("Predict sentiment"):
    if not user_text.strip():
        st.warning("Please enter some text first.")
    else:
        features = vectorizer.transform([clean_text(user_text)])
        prediction = model.predict(features)[0]

        st.subheader("Predicted class")
        if prediction == "Bullish":
            st.success(f"Sentiment: {prediction}")
        elif prediction == "Bearish":
            st.error(f"Sentiment: {prediction}")
        else:
            st.info(f"Sentiment: {prediction}")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(features)[0]
            scores = pd.DataFrame({
                "Class": model.classes_,
                "Probability": probabilities
            }).sort_values("Probability", ascending=False)
            st.subheader("Class probability scores")
            st.dataframe(scores, use_container_width=True)
            st.bar_chart(scores.set_index("Class"))

st.caption("Academic sentiment classification project. Not investment advice.")
