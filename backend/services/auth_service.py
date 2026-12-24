import logging
from typing import Optional, Dict
from src.storage.session_store import get_session_store
from src.storage.models import User
from src.config.settings import settings

logger = logging.getLogger(__name__)


class AuthService:
    def __init__(self):
        self.session_store = get_session_store()

    def login(self, username: str, persona: str) -> Dict:
        try:
            user = self.session_store.get_or_create_user(username, persona)

            existing_sessions = self.session_store.get_user_sessions(user.id, limit=1)

            session_id = None
            if existing_sessions:
                session_id = existing_sessions[0].id
                logger.info(f"Auto-loaded session {session_id} for user {username}")
            else:
                session = self.session_store.create_session(user.id, persona)
                session_id = session.id
                logger.info(f"Created new session {session_id} for user {username}")

            return {
                "user_id": user.id,
                "username": username,
                "persona": persona,
                "session_id": session_id
            }
        except Exception as e:
            logger.error(f"Login failed: {e}")
            raise

    def validate_persona(self, persona: str) -> bool:
        return persona in [settings.PERSONA_DEALER, settings.PERSONA_INTERNAL]


_auth_service_instance = None


def get_auth_service() -> AuthService:
    global _auth_service_instance
    if _auth_service_instance is None:
        _auth_service_instance = AuthService()
    return _auth_service_instance
