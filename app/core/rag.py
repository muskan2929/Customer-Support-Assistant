"""Combines retrieval (ChromaDB) with generation (Hugging Face free LLM)."""

import os
from huggingface_hub import InferenceClient
from app.core.vector_store import get_collection

LLM_MODEL_NAME = "HuggingFaceH4/zephyr-7b-beta"
NUM_RESULTS = 2


def retrieve_context(question: str, n_results: int = NUM_RESULTS):
    collection = get_collection()
    results = collection.query(query_texts=[question], n_results=n_results)

    matched_entries = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        matched_entries.append(
            {"matched_question": doc, "answer": meta["answer"], "category": meta["category"]}
        )
    return matched_entries


def build_prompt(customer_question: str, context_entries: list) -> str:
    context_text = "\n\n".join(
        f"FAQ Q: {entry['matched_question']}\nFAQ A: {entry['answer']}"
        for entry in context_entries
    )

    prompt = f"""You are a helpful customer support assistant.
Answer the customer's question using ONLY the information in the FAQ context below.
If the context does not contain the answer, say you don't have that information
and suggest the customer contact human support.
Keep your answer short, clear, and friendly.

FAQ Context:
{context_text}

Customer question: {customer_question}

Answer:"""
    return prompt


def generate_answer(customer_question: str) -> dict:
    context_entries = retrieve_context(customer_question)

    if not context_entries:
        return {
            "answer": "I don't have information on that. Please contact human support.",
            "sources": [],
        }

    prompt = build_prompt(customer_question, context_entries)

    client = InferenceClient(
        model=LLM_MODEL_NAME,
        token=os.environ["HUGGINGFACEHUB_API_TOKEN"],
    )

    try:
        response = client.text_generation(prompt, max_new_tokens=200, temperature=0.3)
        answer_text = response.strip()
    except Exception as error:
        answer_text = f"Sorry, I couldn't generate an answer right now. ({error})"

    return {"answer": answer_text, "sources": context_entries}


if __name__ == "__main__":
    test_question = "I forgot my password, how do I get back in?"
    result = generate_answer(test_question)
    print("Question:", test_question)
    print("\nAnswer:", result["answer"])
    print("\nSources used:")
    for source in result["sources"]:
        print(f"  - {source['matched_question']} (category: {source['category']})")
