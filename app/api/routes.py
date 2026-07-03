"""Defines the API endpoints for the AI Customer Support Assistant."""

from fastapi import APIRouter, HTTPException

from app.api.schemas import AskRequest, AskResponse, Sentiment, Source
from app.core.rag import generate_answer
from app.core.sentiment import detect_sentiment
from app.core.summarizer import summarize_conversation
from app.core.next_action import suggest_next_action

router = APIRouter()


@router.post("/ask", response_model=AskResponse)
def ask_question(request: AskRequest):
    try:
        rag_result = generate_answer(request.question)
        sentiment_result = detect_sentiment(request.question)

        full_conversation = [msg.model_dump() for msg in request.conversation_history]
        full_conversation.append({"role": "customer", "text": request.question})
        full_conversation.append({"role": "assistant", "text": rag_result["answer"]})

        summary = summarize_conversation(full_conversation)
        next_action = suggest_next_action(full_conversation, sentiment_result["label"])

        return AskResponse(
            answer=rag_result["answer"],
            sources=[Source(**src) for src in rag_result["sources"]],
            sentiment=Sentiment(**sentiment_result),
            summary=summary,
            next_action=next_action,
        )

    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Something went wrong: {error}")


@router.get("/health")
def health_check():
    return {"status": "ok"}
