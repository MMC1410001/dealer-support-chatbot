from fastapi import APIRouter, HTTPException, status
from backend.models.requests import FeedbackRequest
from backend.models.responses import FeedbackResponse
from backend.services.session_service import get_session_service
import logging

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/feedback", tags=["feedback"])


@router.post("/{message_id}", response_model=FeedbackResponse)
async def submit_feedback(message_id: str, request: FeedbackRequest):
    try:
        session_service = get_session_service()

        if request.rating not in ["helpful", "not_helpful"]:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid rating. Must be 'helpful' or 'not_helpful'"
            )

        success = session_service.update_feedback(message_id, request.rating)

        if success:
            return FeedbackResponse(
                success=True,
                message="Feedback submitted successfully"
            )
        else:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to submit feedback"
            )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to submit feedback: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )
