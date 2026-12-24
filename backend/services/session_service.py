import logging
from typing import List, Dict, Optional
from src.storage.session_store import get_session_store
from src.storage.models import ConversationMemory

logger = logging.getLogger(__name__)


class SessionService:
    def __init__(self):
        self.session_store = get_session_store()

    def get_user_sessions(self, user_id: str, limit: int = 10) -> List[Dict]:
        try:
            sessions = self.session_store.get_user_sessions(user_id, limit=limit)
            return [
                {
                    "id": session.id,
                    "user_id": session.user_id,
                    "persona": session.persona,
                    "title": session.title,
                    "started_at": session.started_at,
                    "updated_at": session.updated_at,
                    "is_active": session.is_active,
                    "message_count": session.message_count
                }
                for session in sessions
            ]
        except Exception as e:
            logger.error(f"Failed to get user sessions: {e}")
            raise

    def create_session(self, user_id: str, persona: str) -> Dict:
        try:
            session = self.session_store.create_session(user_id, persona)
            return {
                "id": session.id,
                "user_id": session.user_id,
                "persona": session.persona,
                "title": session.title,
                "started_at": session.started_at,
                "updated_at": session.updated_at,
                "is_active": session.is_active,
                "message_count": session.message_count
            }
        except Exception as e:
            logger.error(f"Failed to create session: {e}")
            raise

    def get_session_messages(self, session_id: str) -> List[Dict]:
        try:
            qa_pairs = self.session_store.get_session_messages(session_id)

            messages = []
            for qa in qa_pairs:
                messages.append({
                    "role": "user",
                    "content": qa.question.content,
                })
                messages.append({
                    "role": "assistant",
                    "content": qa.response.content,
                    "message_id": qa.id,
                    "citations": [s.text_snippet for s in qa.sources if s.text_snippet] if qa.sources else [],
                    "metadata": {
                        "query_type": qa.analytics.query_type if qa.analytics else None,
                        "confidence": qa.analytics.final_confidence if qa.analytics else None,
                        "feedback_rating": qa.feedback.rating if qa.feedback else None,
                    }
                })

            return messages
        except Exception as e:
            logger.error(f"Failed to get session messages: {e}")
            raise

    def get_session_memory(self, session_id: str) -> Optional[Dict]:
        try:
            memory = self.session_store.get_session_memory(session_id)
            if memory:
                return memory.to_dict()
            return None
        except Exception as e:
            logger.error(f"Failed to get session memory: {e}")
            return None

    def archive_session(self, session_id: str) -> bool:
        try:
            self.session_store.archive_session(session_id)
            return True
        except Exception as e:
            logger.error(f"Failed to archive session: {e}")
            raise

    def update_feedback(self, message_id: str, rating: str) -> bool:
        try:
            self.session_store.update_feedback(message_id, rating)
            return True
        except Exception as e:
            logger.error(f"Failed to update feedback: {e}")
            raise


_session_service_instance = None


def get_session_service() -> SessionService:
    global _session_service_instance
    if _session_service_instance is None:
        _session_service_instance = SessionService()
    return _session_service_instance
