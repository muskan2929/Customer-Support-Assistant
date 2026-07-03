from app.core.next_action import suggest_next_action


def test_negative_sentiment_always_escalates():
    messages = [{"role": "customer", "text": "This is unacceptable!"}]
    action = suggest_next_action(messages, sentiment_label="Negative")
    assert action == "Escalate"


def test_empty_conversation_defaults_to_follow_up():
    action = suggest_next_action([], sentiment_label="Neutral")
    assert action == "Follow-up"
