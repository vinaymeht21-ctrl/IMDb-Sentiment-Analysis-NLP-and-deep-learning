from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import streamlit as st
import tensorflow as tf
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


st.set_page_config(
    page_title="IMDb Sentiment Analyzer",
    page_icon="🎬",
    layout="centered",
)

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "models" / "imdb_ann_model.keras"
VECTORIZER_PATH = APP_DIR / "models" / "tfidf_vectorizer.joblib"
DECISION_THRESHOLD = 0.50
MAX_REVIEW_CHARS = 20_000

# Keep this preprocessing in sync with the notebook used to train the model.
NEGATION_WORDS = {"no", "nor", "not", "never", "n't"}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - NEGATION_WORDS
STEMMER = PorterStemmer()
TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")
HTML_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)

POSITIVE_SAMPLE = (
    "An excellent movie with brilliant acting and a wonderful story. "
    "The direction, performances, and soundtrack all work beautifully."
)
NEGATIVE_SAMPLE = (
    "A boring and disappointing film. The story is weak, the acting is flat, "
    "and I would never recommend it."
)


@st.cache_resource(show_spinner="Loading the sentiment model...")
def load_artifacts() -> tuple[Any, Any]:
    """Load the trained ANN and fitted TF-IDF vectorizer once per app process."""
    missing_files = [
        str(path.relative_to(APP_DIR))
        for path in (MODEL_PATH, VECTORIZER_PATH)
        if not path.is_file()
    ]
    if missing_files:
        raise FileNotFoundError(
            "Missing model artifact(s): " + ", ".join(missing_files)
        )

    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    vectorizer = joblib.load(VECTORIZER_PATH)

    model_features = int(model.input_shape[-1])
    vectorizer_features = len(vectorizer.vocabulary_)
    if model_features != vectorizer_features:
        raise ValueError(
            "The model and vectorizer do not match: "
            f"model expects {model_features:,} features, but the vectorizer has "
            f"{vectorizer_features:,}. Use the two artifacts exported together."
        )

    return model, vectorizer


def preprocess_review(review: str) -> str:
    """Apply the same cleaning, tokenization, stopword, and stemming steps as training."""
    if review is None:
        review = ""

    text = html.unescape(str(review))
    text = HTML_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = text.lower()
    tokens = TOKEN_RE.findall(text)
    tokens = [token for token in tokens if token not in STOP_WORDS]
    return " ".join(STEMMER.stem(token) for token in tokens)


def predict_sentiment(review: str, model: Any, vectorizer: Any) -> dict[str, float | str]:
    """Return the ANN's positive-class score and threshold-based sentiment label."""
    cleaned_review = preprocess_review(review)
    if not cleaned_review:
        raise ValueError(
            "There is no usable review text after preprocessing. Try a longer review "
            "with ordinary English words."
        )

    sparse_features = vectorizer.transform([cleaned_review])
    if sparse_features.nnz == 0:
        raise ValueError(
            "The review has no terms from the model's learned vocabulary. "
            "Try using more descriptive English text."
        )

    dense_features = sparse_features.toarray().astype(np.float32, copy=False)
    raw_score = model.predict(dense_features, verbose=0)
    positive_score = float(np.asarray(raw_score).reshape(-1)[0])

    if not np.isfinite(positive_score) or not 0.0 <= positive_score <= 1.0:
        raise ValueError("The model returned an invalid sentiment score.")

    sentiment = "Positive" if positive_score >= DECISION_THRESHOLD else "Negative"
    return {"sentiment": sentiment, "positive_score": positive_score}


def main() -> None:
    st.markdown(
        """
        <style>
            .block-container {max-width: 900px; padding-top: 2.2rem; padding-bottom: 3rem;}
            .app-subtitle {font-size: 1.02rem; opacity: 0.78; margin-top: -0.5rem;}
            div[data-testid="stMetric"] {padding: 0.8rem 1rem; border-radius: 0.8rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("🎬 IMDb Sentiment Analyzer")
    st.markdown(
        '<p class="app-subtitle">Paste a movie review and see whether the model reads it as positive or negative.</p>',
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.subheader("About this model")
        st.write("A TensorFlow/Keras ANN trained on TF-IDF features from IMDb movie reviews.")
        st.markdown("**Pipeline**")
        st.caption("HTML and URL cleanup → tokenization → stopword filtering → Porter stemming → TF-IDF → ANN")
        st.markdown("**Decision threshold**")
        st.caption("0.50 — the same threshold used in the notebook")
        st.markdown("**Feature count**")
        st.caption("10,000 TF-IDF features")

    try:
        model, vectorizer = load_artifacts()
    except Exception as exc:
        st.error("The model files could not be loaded.")
        st.write(
            "Check that both files are inside the project's `models/` folder and "
            "that the dependencies in `requirements.txt` are installed."
        )
        with st.expander("Technical details"):
            st.code(f"{type(exc).__name__}: {exc}")
        st.stop()

    st.success("Model and vectorizer loaded")

    if "review_text" not in st.session_state:
        st.session_state.review_text = ""

    st.markdown("### Enter a review")
    sample_col1, sample_col2 = st.columns(2)
    with sample_col1:
        if st.button("Load positive example", use_container_width=True):
            st.session_state.review_text = POSITIVE_SAMPLE
    with sample_col2:
        if st.button("Load negative example", use_container_width=True):
            st.session_state.review_text = NEGATIVE_SAMPLE

    with st.form("sentiment_form"):
        review_text = st.text_area(
            "Movie review",
            key="review_text",
            height=220,
            max_chars=MAX_REVIEW_CHARS,
            placeholder="Example: The story was engaging, the acting was excellent, and I loved every minute of it...",
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button(
            "Analyze sentiment",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        if not review_text.strip():
            st.warning("Enter a review before running the prediction.")
        else:
            with st.spinner("Analyzing the review..."):
                try:
                    result = predict_sentiment(review_text, model, vectorizer)
                except ValueError as exc:
                    st.warning(str(exc))
                except Exception as exc:
                    st.error("Something went wrong while generating the prediction.")
                    with st.expander("Technical details"):
                        st.code(f"{type(exc).__name__}: {exc}")
                else:
                    sentiment = str(result["sentiment"])
                    positive_score = float(result["positive_score"])
                    negative_score = 1.0 - positive_score

                    st.divider()
                    st.markdown("### Prediction")
                    if sentiment == "Positive":
                        st.success("Positive review")
                    else:
                        st.error("Negative review")

                    score_col1, score_col2 = st.columns(2)
                    score_col1.metric("Positive-class score", f"{positive_score:.1%}")
                    score_col2.metric("Negative-class score", f"{negative_score:.1%}")
                    st.progress(positive_score)
                    st.caption(
                        f"The model labels a review as positive at scores of "
                        f"{DECISION_THRESHOLD:.2f} or higher. These are model scores, "
                        "not calibrated probabilities."
                    )

    st.divider()
    st.caption(
        "This is a portfolio demo. It can misread sarcasm, mixed opinions, and reviews "
        "that differ from the IMDb training data."
    )
    st.caption("Built with Streamlit · TensorFlow/Keras · scikit-learn · NLTK")


if __name__ == "__main__":
    main()
