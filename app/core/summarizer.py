"""Summarizes a customer support conversation using the free Hugging Face LLM."""

import os
from huggingface_hub import InferenceClient

LLM_MODEL_NAME = "HuggingFaceH4/zephyr-7b-beta"


def format_conversation(messages: list) -> str:
    lines = []
    for msg in messages:
        speaker = "Customer" if msg["role"] == "customer" else "Assistant"
        lines.append(f"{speaker}: {msg['text']}")
    return "\n".join(lines)


def summarize_conversation(messages: list) -> str:
    if not messages:
        return "No conversation to summarize yet."

    transcript = format_conversation(messages)

    prompt = f"""Summarize the following customer support conversation in 2-3 short sentences.
Focus on: what the customer needed, what was resolved, and what (if anything) is still pending.

Conversation:
{transcript}

Summary:"""

    client = InferenceClient(
        model=LLM_MODEL_NAME,
        token=os.environ["HUGGINGFACEHUB_API_TOKEN"],
    )

    try:
        response = client.text_generation(prompt, max_new_tokens=120, temperature=0.3)
        return response.strip()
    except Exception as error:
        return f"Summary unavailable right now. ({error})"


if __name__ == "__main__":
    test_conversation = [
        {"role": "customer", "text": "I forgot my password and can't log in."},
        {"role": "assistant", "text": "Go to Settings > Account > Reset Password. You'll get an email with a reset link valid for 30 minutes."},
        {"role": "customer", "text": "Got it, thank you! That worked."},
    ]
    summary = summarize_conversation(test_conversation)
    print("Summary:", summary)
