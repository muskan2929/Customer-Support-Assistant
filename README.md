# 💬 AI Customer Support Assistant

A production-style, beginner-friendly Generative AI project that helps customer
support teams answer questions using Retrieval-Augmented Generation (RAG),
detect customer sentiment, summarize conversations, and suggest next actions —
built entirely with free tools.

## Features
- 🔍 RAG-based question answering over a company FAQ knowledge base
- 📄 Source document citation
- 😊 Sentiment detection (Positive / Neutral / Negative)
- 📝 Conversation summarization
- ➡️ Suggested next action (Resolved / Escalate / Follow-up)
- 🖥️ FastAPI backend + Streamlit chat frontend

## Tech Stack
Python, LangChain-style RAG, Hugging Face Inference API (zephyr-7b-beta),
Hugging Face transformers (local sentiment model), ChromaDB, Sentence
Transformers (all-MiniLM-L6-v2), FastAPI, Pydantic, Streamlit, pytest.

No paid APIs used — no OpenAI, Anthropic, Gemini, Pinecone, or AWS.

## Project Structure
