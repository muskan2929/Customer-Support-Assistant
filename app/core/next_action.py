"""Suggests the next action for a support agent: Resolved, Escalate, or Follow-up."""

import os
from huggingface_hub import InferenceClient
from app.core.summarizer import format_conversation

LLM_MODEL_NAME = "HuggingFaceH4/zephyr-7b-beta"
VALID_ACTIONS = {"Resolved", "Escalate", "Follow-up"}


def suggest_next_action(messages: list, sentiment_label: str) -> str:
    if not messages:
        return "Follow-up"

    if sentiment_label == "Negative":
        return "Escalate"

    return _ask_llm_for_action(messages)


def _ask_llm_for_action(messages: list) -> str:
    transcript = format_conversation(messages)

    prompt = f"""Read the following customer support conversation and decide the
best next action for the support agent. Respond with EXACTLY ONE WORD from
this list: Resolved, Escalate, Follow-up.

- Resolved: the customer's issue was fully answered and they confirmed it worked.
- Follow-up: the issue was answered but not yet confirmed, or needs more info.
- Escalate: the issue is unresolved, complex, or the customer is unhappy.

Conversation:
{transcript}

Next action (one word only):"""

    client = InferenceClient(
        model=LLM_MODEL_NAME,
        token=os.environ["HUGGINGFACEHUB_API_TOKEN"],
    )

    try:
        response = client.text_generation(prompt, max_new_tokens=10, temperature=0.1)
        action = response.strip().split()[0].strip(".,!")
        if action in VALID_ACTIONS:
            return action
        return "Follow-up"
    except Exception as error:
        print(f"Next action suggestion failed: {error}")
        return "Follow-up"


if __name__ == "__main__":
    resolved_conversation = [
        {"role": "customer", "text": "I forgot my password and can't log in."},
        {"role": "assistant", "text": "Go to Settings > Account > Reset Password."},
        {"role": "customer", "text": "Got it, thank you! That worked."},
    ]
    unresolved_conversation = [
        {"role": "customer", "text": "I was charged twice this month and I'm furious!"},
        {"role": "assistant", "text": "I'm sorry to hear that. Let me look into it."},
    ]
    print("Resolved case:", suggest_next_action(resolved_conversation, "Positive"))
    print("Escalate case:", suggest_next_action(unresolved_conversation, "Negative"))
