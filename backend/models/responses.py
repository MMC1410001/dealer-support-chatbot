from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime


class LoginResponse(BaseModel):
    user_id: str
    username: str
    persona: str
    session_id: Optional[str] = None


class SessionResponse(BaseModel):
    id: str
    user_id: str
    persona: str
    title: Optional[str] = None
    started_at: datetime
    updated_at: datetime
    is_active: bool
    message_count: int


class MessageResponse(BaseModel):
    role: str
    content: str
    message_id: Optional[str] = None
    citations: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class QueryResponse(BaseModel):
    response: str
    confidence: float
    citations: List[str] = Field(default_factory=list)
    message_id: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class FeedbackResponse(BaseModel):
    success: bool
    message: str
