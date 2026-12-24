from fastapi import APIRouter, HTTPException, status
from backend.models.requests import LoginRequest
from backend.models.responses import LoginResponse
from backend.services.auth_service import get_auth_service
import logging

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/login", response_model=LoginResponse)
async def login(request: LoginRequest):
    try:
        auth_service = get_auth_service()

        if not auth_service.validate_persona(request.persona):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid persona. Must be 'dealer' or 'internal'"
            )

        result = auth_service.login(request.username, request.persona)

        return LoginResponse(**result)
    except Exception as e:
        logger.error(f"Login failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@router.post("/logout")
async def logout():
    return {"message": "Logged out successfully"}
