from app.core.sentiment import detect_sentiment


def test_detect_sentiment_returns_valid_label():
    result = detect_sentiment("This is great, thank you!")
    assert result["label"] in {"Positive", "Neutral", "Negative"}


def test_detect_sentiment_negative_message():
    result = detect_sentiment("This is terrible, I'm furious and want a refund!")
    assert result["label"] == "Negative"


def test_detect_sentiment_handles_empty_input():
    result = detect_sentiment("")
    assert result["label"] == "Neutral"
    assert result["confidence"] == 0.0
