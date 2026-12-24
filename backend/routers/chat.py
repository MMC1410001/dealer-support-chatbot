from fastapi import APIRouter, HTTPException, status, Query
from typing import List
from backend.models.requests import QueryRequest, CreateSessionRequest
from backend.models.responses import (
    QueryResponse,
    SessionResponse,
    MessageResponse
)
from backend.services.agent_service import get_agent_service
from backend.services.session_service import get_session_service
import logging

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/chat", tags=["chat"])


@router.post("/query", response_model=QueryResponse)
async def process_query(request: QueryRequest, user_id: str = Query(...), persona: str = Query(...)):
    try:
        agent_service = get_agent_service()

        result = agent_service.process_query(
            query=request.query,
            user_id=user_id,
            persona=persona,
            session_id=request.session_id
        )

        return QueryResponse(**result)
    except Exception as e:
        logger.error(f"Query processing failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@router.get("/sessions", response_model=List[SessionResponse])
async def get_sessions(user_id: str = Query(...), limit: int = Query(10)):
    try:
        session_service = get_session_service()
        sessions = session_service.get_user_sessions(user_id, limit=limit)
        return [SessionResponse(**session) for session in sessions]
    except Exception as e:
        logger.error(f"Failed to get sessions: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@router.post("/sessions", response_model=SessionResponse)
async def create_session(request: CreateSessionRequest):
    try:
        session_service = get_session_service()
        session = session_service.create_session(request.user_id, request.persona)
        return SessionResponse(**session)
    except Exception as e:
        logger.error(f"Failed to create session: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@router.get("/sessions/{session_id}/messages", response_model=List[MessageResponse])
async def get_session_messages(session_id: str):
    try:
        session_service = get_session_service()
        messages = session_service.get_session_messages(session_id)
        return [MessageResponse(**msg) for msg in messages]
    except Exception as e:
        logger.error(f"Failed to get session messages: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@router.delete("/sessions/{session_id}")
async def archive_session(session_id: str):
    try:
        session_service = get_session_service()
        success = session_service.archive_session(session_id)
        if success:
            return {"message": "Session archived successfully"}
        else:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to archive session"
            )
    except Exception as e:
        logger.error(f"Failed to archive session: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )
