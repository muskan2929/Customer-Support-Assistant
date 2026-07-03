"""Streamlit chat interface for the AI Customer Support Assistant."""

import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/ask"

st.set_page_config(page_title="AI Customer Support Assistant", page_icon="💬")
st.title("💬 AI Customer Support Assistant")
st.caption("Ask a question and get an AI-generated answer grounded in our FAQ knowledge base.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    role = "user" if msg["role"] == "customer" else "assistant"
    with st.chat_message(role):
        st.write(msg["text"])

user_question = st.chat_input("Type your question here...")

if user_question:
    with st.chat_message("user"):
        st.write(user_question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = requests.post(
                    API_URL,
                    json={
                        "question": user_question,
                        "conversation_history": st.session_state.messages,
                    },
                    timeout=60,
                )
                response.raise_for_status()
                result = response.json()

                st.write(result["answer"])

                if result["sources"]:
                    with st.expander("📄 Sources used"):
                        for src in result["sources"]:
                            st.markdown(f"**Q:** {src['matched_question']}")
                            st.markdown(f"**A:** {src['answer']}")
                            st.markdown(f"*Category: {src['category']}*")
                            st.divider()

                with st.sidebar:
                    st.subheader("📊 Conversation Insights")

                    sentiment_label = result["sentiment"]["label"]
                    sentiment_emoji = {"Positive": "🟢", "Neutral": "🟡", "Negative": "🔴"}.get(sentiment_label, "⚪")
                    st.metric("Sentiment", f"{sentiment_emoji} {sentiment_label}", f"{result['sentiment']['confidence']:.0%} confidence")

                    action_emoji = {"Resolved": "✅", "Follow-up": "🔁", "Escalate": "🚨"}.get(result["next_action"], "❓")
                    st.metric("Suggested Next Action", f"{action_emoji} {result['next_action']}")

                    st.markdown("**Conversation Summary**")
                    st.info(result["summary"])

                st.session_state.messages.append({"role": "customer", "text": user_question})
                st.session_state.messages.append({"role": "assistant", "text": result["answer"]})

            except requests.exceptions.ConnectionError:
                st.error("⚠️ Could not connect to the backend API. Make sure the FastAPI server is running.")
            except requests.exceptions.Timeout:
                st.error("⚠️ The request timed out. The free AI model may be slow to start — please try again.")
            except Exception as error:
                st.error(f"⚠️ Something went wrong: {error}")

with st.sidebar:
    st.divider()
    if st.button("🗑️ Clear conversation"):
        st.session_state.messages = []
        st.rerun()
