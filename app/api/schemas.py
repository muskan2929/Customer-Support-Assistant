"""Pydantic models for API requests and responses."""

from pydantic import BaseModel
from typing import List, Optional


class Message(BaseModel):
    role: str
    text: str


class AskRequest(BaseModel):
    question: str
    conversation_history: Optional[List[Message]] = []


class Source(BaseModel):
    matched_question: str
    answer: str
    category: str


class Sentiment(BaseModel):
    label: str
    confidence: float


class AskResponse(BaseModel):
    answer: str
    sources: List[Source]
    sentiment: Sentiment
    summary: str
    next_action: str
