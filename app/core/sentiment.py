"""Detects customer sentiment using a free local Hugging Face model."""

from transformers import pipeline

SENTIMENT_MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"

_LABEL_MAP = {"negative": "Negative", "neutral": "Neutral", "positive": "Positive"}

_sentiment_pipeline = None


def _get_pipeline():
    global _sentiment_pipeline
    if _sentiment_pipeline is None:
        _sentiment_pipeline = pipeline("sentiment-analysis", model=SENTIMENT_MODEL_NAME)
    return _sentiment_pipeline


def detect_sentiment(customer_message: str) -> dict:
    if not customer_message or not customer_message.strip():
        return {"label": "Neutral", "confidence": 0.0}

    try:
        sentiment_pipeline = _get_pipeline()
        result = sentiment_pipeline(customer_message)[0]
        raw_label = result["label"].lower()
        label = _LABEL_MAP.get(raw_label, "Neutral")
        confidence = round(result["score"], 2)
        return {"label": label, "confidence": confidence}
    except Exception as error:
        print(f"Sentiment detection failed: {error}")
        return {"label": "Neutral", "confidence": 0.0}


if __name__ == "__main__":
    test_messages = [
        "This is absolutely ridiculous, I've been charged twice and no one is helping me!",
        "How do I reset my password?",
        "Thank you so much, that fixed my issue perfectly!",
    ]
    for message in test_messages:
        result = detect_sentiment(message)
        print(f"Message: {message}")
        print(f"Sentiment: {result['label']} (confidence: {result['confidence']})")
        print("---")
