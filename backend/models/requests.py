from pydantic import BaseModel, Field
from typing import Optional, List


class LoginRequest(BaseModel):
    username: str = Field(..., description="User email address")
    persona: str = Field(..., description="User persona (dealer or internal)")


class QueryRequest(BaseModel):
    query: str = Field(..., description="User's question")
    session_id: str = Field(..., description="Session ID")


class CreateSessionRequest(BaseModel):
    user_id: str = Field(..., description="User ID")
    persona: str = Field(..., description="User persona")


class FeedbackRequest(BaseModel):
    rating: str = Field(..., description="Feedback rating (helpful or not_helpful)")
