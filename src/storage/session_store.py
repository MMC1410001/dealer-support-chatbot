"""MongoDB-based session store with Q&A pair storage.

Stores conversations as Q&A pairs with full analytics, sources, and feedback.
Supports archive-on-delete for debugging (never hard delete).
"""

import logging
import uuid
import os
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any

from src.storage.mongodb_database import get_mongodb
from src.storage.models import (
    User,
    Session,
    QAPair,
    Question,
    Response,
    Source,
    Analytics,
    Feedback,
    Debug,
    DisplayInfo,
    TokenUsage,
    LatencyBreakdown,
    ArchivedSession,
    ConversationHistoryItem,
    ConversationMemory,
    ConversationSummaryRecord,
)

logger = logging.getLogger(__name__)

# App version for tracing
APP_VERSION = os.getenv("APP_VERSION", "1.0.0")
ENVIRONMENT = os.getenv("ENVIRONMENT", "dev")


class SessionStore:
    """Service for storing and retrieving sessions with Q&A pairs."""

    def __init__(self):
        self.db = get_mongodb()
        self._ensure_indexes()

    def _ensure_indexes(self):
        """Create indexes for efficient queries."""
        try:
            # Messages collection indexes
            self.db.messages.create_index([("session_id", 1), ("message_index", 1)])
            self.db.messages.create_index([("user_id", 1), ("question.asked_at", -1)])
            self.db.messages.create_index([("analytics.final_confidence", 1)])
            self.db.messages.create_index([("analytics.detected_product", 1)])
            self.db.messages.create_index([("analytics.query_type", 1)])
            self.db.messages.create_index([("analytics.escalated", 1)])
            self.db.messages.create_index([("trace_id", 1)])

            # Sessions collection indexes
            self.db.sessions.create_index([("user_id", 1), ("updated_at", -1)])
            self.db.sessions.create_index([("is_active", 1)])

            logger.info("MongoDB indexes created/verified")
        except Exception as e:
            logger.warning("Could not create indexes: %s", e)

    # ==================== USER OPERATIONS ====================

    def get_or_create_user(self, username: str, persona: str = "dealer") -> User:
        """Get existing user or create new one."""
        user_doc = self.db.users.find_one({"username": username})

        if user_doc:
            self.db.users.update_one(
                {"_id": user_doc["_id"]},
                {"$set": {"last_active": datetime.now(), "persona": persona}}
            )
            return User(
                id=user_doc["_id"],
                username=user_doc["username"],
                persona=persona,
                created_at=user_doc.get("created_at", datetime.now()),
            )

        new_user = {
            "_id": str(uuid.uuid4()),
            "username": username,
            "persona": persona,
            "created_at": datetime.now(),
            "last_active": datetime.now(),
        }
        self.db.users.insert_one(new_user)
        logger.info("Created new user: %s", username)
        return User(
            id=new_user["_id"],
            username=username,
            persona=persona,
            created_at=new_user["created_at"],
        )

    # ==================== SESSION OPERATIONS ====================

    def create_session(self, user_id: str, persona: str = "dealer") -> Session:
        """Create a new chat session."""
        session_id = str(uuid.uuid4())
        now = datetime.now()

        session_doc = {
            "_id": session_id,
            "user_id": user_id,
            "persona": persona,
            "title": None,
            "started_at": now,
            "updated_at": now,
            "is_active": True,
            "message_count": 0,
        }
        self.db.sessions.insert_one(session_doc)
        logger.info("Created session %s for user %s", session_id, user_id)

        return Session(
            id=session_id,
            user_id=user_id,
            persona=persona,
            started_at=now,
            updated_at=now,
        )

    def get_session(self, session_id: str) -> Optional[Session]:
        """Get a session by ID."""
        doc = self.db.sessions.find_one({"_id": session_id})
        if not doc:
            return None

        return Session(
            id=doc["_id"],
            user_id=doc["user_id"],
            persona=doc.get("persona", "dealer"),
            title=doc.get("title"),
            started_at=doc.get("started_at", datetime.now()),
            updated_at=doc.get("updated_at", datetime.now()),
            is_active=doc.get("is_active", True),
            message_count=doc.get("message_count", 0),
        )

    def get_user_sessions(
        self,
        user_id: str,
        limit: int = 20,
        active_only: bool = True
    ) -> List[Session]:
        """Get user's sessions for sidebar display."""
        query = {"user_id": user_id}
        if active_only:
            query["is_active"] = True

        cursor = self.db.sessions.find(query).sort("updated_at", -1).limit(limit)

        return [
            Session(
                id=doc["_id"],
                user_id=doc["user_id"],
                persona=doc.get("persona", "dealer"),
                title=doc.get("title"),
                started_at=doc.get("started_at", datetime.now()),
                updated_at=doc.get("updated_at", datetime.now()),
                is_active=doc.get("is_active", True),
                message_count=doc.get("message_count", 0),
            )
            for doc in cursor
        ]

    def update_session_title(self, session_id: str, title: str):
        """Update session title."""
        self.db.sessions.update_one(
            {"_id": session_id},
            {"$set": {"title": title, "updated_at": datetime.now()}}
        )

    # ==================== Q&A PAIR OPERATIONS ====================

    def add_qa_pair(
        self,
        session_id: str,
        user_id: str,
        persona: str,
        question_content: str,
        response_content: str,
        sources: Optional[List[Dict]] = None,
        analytics: Optional[Dict] = None,
        debug: Optional[Dict] = None,
    ) -> QAPair:
        """Add a complete Q&A pair to the session.

        This is the main storage method - stores question + response together.
        """
        # Get current message count for index
        session = self.get_session(session_id)
        message_index = session.message_count if session else 0

        now = datetime.now()
        qa_id = str(uuid.uuid4())

        # Build source objects
        source_list = []
        if sources:
            for s in sources:
                source_list.append(Source(
                    chunk_id=s.get("chunk_id"),
                    product_name=s.get("product_name"),
                    doc_type=s.get("doc_type"),
                    page=s.get("page"),
                    score=s.get("score"),
                    text_snippet=s.get("text_snippet"),
                ))

        # Build analytics object
        analytics_obj = None
        if analytics:
            tokens = None
            if analytics.get("tokens"):
                tokens = TokenUsage(**analytics["tokens"])

            latency_breakdown = None
            if analytics.get("latency_breakdown"):
                latency_breakdown = LatencyBreakdown(**analytics["latency_breakdown"])

            # Calculate total cost (LLM + embedding)
            llm_cost = analytics.get("cost_usd", 0) or 0
            embedding_cost = analytics.get("embedding_cost_usd", 0) or 0
            total_cost = llm_cost + embedding_cost

            analytics_obj = Analytics(
                query_type=analytics.get("query_type"),
                query_intent=analytics.get("query_intent"),
                detected_product=analytics.get("detected_product"),
                detected_product_family=analytics.get("detected_product_family"),
                classification_method=analytics.get("classification_method"),
                classification_confidence=analytics.get("classification_confidence"),
                retrieval_strategy=analytics.get("retrieval_strategy"),
                retrieval_confidence=analytics.get("retrieval_confidence"),
                chunks_retrieved=analytics.get("chunks_retrieved"),
                chunks_after_rerank=analytics.get("chunks_after_rerank"),
                llm_model=analytics.get("llm_model"),
                llm_confidence=analytics.get("llm_confidence"),
                final_confidence=analytics.get("final_confidence"),
                escalated=analytics.get("escalated", False),
                latency_ms=analytics.get("latency_ms"),
                latency_breakdown=latency_breakdown,
                tokens=tokens,
                cost_usd=total_cost,  # Total cost (LLM + embedding)
                llm_cost_usd=llm_cost,  # LLM cost only
                embedding_tokens=analytics.get("embedding_tokens"),
                embedding_cost_usd=embedding_cost,  # Embedding cost only
                retry_count=analytics.get("retry_count", 0),
                route_path=analytics.get("route_path", []),
            )

        # Build debug object
        debug_obj = None
        if debug:
            debug_obj = Debug(
                errors=debug.get("errors", []),
                warnings=debug.get("warnings", []),
                raw_scores=debug.get("raw_scores", []),
            )

        # Build display info for MongoDB Compass
        confidence = analytics.get("final_confidence", 0) if analytics else 0
        latency = analytics.get("latency_ms", 0) if analytics else 0
        display_title = f"{analytics.get('query_type', 'query')} - {analytics.get('detected_product', 'general')}" if analytics else "query"

        display = DisplayInfo(
            title=display_title[:50],
            status=f"{'OK' if confidence >= 0.6 else 'LOW'} {confidence:.0%}",
            duration=f"{latency/1000:.1f}s" if latency else None,
        )

        # Create Q&A pair document
        qa_doc = {
            "_id": qa_id,
            "trace_id": str(uuid.uuid4()),
            "environment": ENVIRONMENT,
            "app_version": APP_VERSION,
            "session_id": session_id,
            "user_id": user_id,
            "persona": persona,
            "message_index": message_index,
            "question": {
                "content": question_content,
                "asked_at": now,
            },
            "response": {
                "content": response_content,
                "generated_at": now,
            },
            "sources": [s.model_dump() for s in source_list],
            "analytics": analytics_obj.model_dump() if analytics_obj else None,
            "feedback": None,
            "debug": debug_obj.model_dump() if debug_obj else None,
            "_display": display.model_dump(),
        }

        self.db.messages.insert_one(qa_doc)

        # Update session
        title_update = {}
        if message_index == 0:
            # Auto-generate title from first question
            title = question_content[:50] + ("..." if len(question_content) > 50 else "")
            title_update["title"] = title

        self.db.sessions.update_one(
            {"_id": session_id},
            {
                "$set": {"updated_at": now, **title_update},
                "$inc": {"message_count": 1}
            }
        )

        logger.info("Added Q&A pair to session %s (index=%d)", session_id, message_index)

        return QAPair(
            id=qa_id,
            session_id=session_id,
            user_id=user_id,
            persona=persona,
            message_index=message_index,
            question=Question(content=question_content, asked_at=now),
            response=Response(content=response_content, generated_at=now),
            sources=source_list,
            analytics=analytics_obj,
            debug=debug_obj,
        )

    def get_session_messages(self, session_id: str) -> List[QAPair]:
        """Get all Q&A pairs for a session, ordered by message_index."""
        cursor = self.db.messages.find(
            {"session_id": session_id}
        ).sort("message_index", 1)

        qa_pairs = []
        for doc in cursor:
            qa_pairs.append(self._doc_to_qa_pair(doc))

        return qa_pairs

    def _doc_to_qa_pair(self, doc: Dict) -> QAPair:
        """Convert MongoDB document to QAPair object."""
        # Parse sources
        sources = []
        for s in doc.get("sources", []):
            sources.append(Source(**s))

        # Parse analytics
        analytics = None
        if doc.get("analytics"):
            a = doc["analytics"]
            tokens = TokenUsage(**a["tokens"]) if a.get("tokens") else None
            latency_breakdown = LatencyBreakdown(**a["latency_breakdown"]) if a.get("latency_breakdown") else None
            analytics = Analytics(
                **{k: v for k, v in a.items() if k not in ["tokens", "latency_breakdown"]},
                tokens=tokens,
                latency_breakdown=latency_breakdown,
            )

        # Parse feedback
        feedback = None
        if doc.get("feedback"):
            feedback = Feedback(**doc["feedback"])

        # Parse debug
        debug = None
        if doc.get("debug"):
            debug = Debug(**doc["debug"])

        return QAPair(
            id=doc["_id"],
            trace_id=doc.get("trace_id", ""),
            environment=doc.get("environment", "dev"),
            app_version=doc.get("app_version", "1.0.0"),
            session_id=doc["session_id"],
            user_id=doc["user_id"],
            persona=doc.get("persona", "dealer"),
            message_index=doc.get("message_index", 0),
            question=Question(**doc["question"]),
            response=Response(**doc["response"]),
            sources=sources,
            analytics=analytics,
            feedback=feedback,
            debug=debug,
        )

    # ==================== FEEDBACK OPERATIONS ====================

    def update_feedback(
        self,
        message_id: str,
        rating: Optional[str],
        comment: Optional[str] = None
    ):
        """Update feedback for a Q&A pair.

        Args:
            message_id: The Q&A pair ID
            rating: "helpful", "not_helpful", or None to clear
            comment: Optional feedback comment
        """
        if rating is None:
            self.db.messages.update_one(
                {"_id": message_id},
                {"$unset": {"feedback": ""}}
            )
            logger.info("Cleared feedback for message %s", message_id)
            return

        self.db.messages.update_one(
            {"_id": message_id},
            {
                "$set": {
                    "feedback": {
                        "rating": rating,
                        "rated_at": datetime.now(),
                        "comment": comment,
                    }
                }
            }
        )
        logger.info("Updated feedback for message %s: %s", message_id, rating)

    # ==================== ARCHIVE OPERATIONS ====================

    def archive_session(self, session_id: str, archived_by: str = "user"):
        """Archive a session (soft delete).

        Moves session and all its messages to archived_sessions collection.
        """
        # Get session
        session = self.get_session(session_id)
        if not session:
            logger.warning("Session %s not found for archiving", session_id)
            return

        # Get all messages
        messages = self.get_session_messages(session_id)

        # Create archive document
        archive_doc = {
            "_id": str(uuid.uuid4()),
            "original_session_id": session_id,
            "user_id": session.user_id,
            "persona": session.persona,
            "title": session.title,
            "started_at": session.started_at,
            "updated_at": session.updated_at,
            "message_count": session.message_count,
            "messages": [m.model_dump() for m in messages],
            "archived_at": datetime.now(),
            "archived_by": archived_by,
            "archive_reason": "user_delete",
        }

        # Insert to archive
        self.db.archived_sessions.insert_one(archive_doc)

        # Delete from active collections
        self.db.messages.delete_many({"session_id": session_id})
        self.db.sessions.delete_one({"_id": session_id})

        logger.info("Archived session %s (%d messages)", session_id, len(messages))

    # ==================== CONTEXT MEMORY ====================

    def get_conversation_history_for_llm(
        self,
        session_id: str,
        max_turns: int = 5
    ) -> List[ConversationHistoryItem]:
        """Get conversation history formatted for LLM context."""
        qa_pairs = self.get_session_messages(session_id)

        # Take last N pairs
        recent = qa_pairs[-max_turns:]

        history = []
        for qa in recent:
            # Add user message
            history.append(ConversationHistoryItem(
                role="user",
                content=qa.question.content,
                query_type=qa.analytics.query_type if qa.analytics else None,
                detected_product=qa.analytics.detected_product if qa.analytics else None,
            ))
            # Add assistant message
            history.append(ConversationHistoryItem(
                role="assistant",
                content=qa.response.content,
                query_type=qa.analytics.query_type if qa.analytics else None,
                detected_product=qa.analytics.detected_product if qa.analytics else None,
            ))

        return history

    # ==================== ENTITY MEMORY ====================

    def get_session_memory(self, session_id: str) -> Optional[ConversationMemory]:
        """Get or create entity memory for a session.

        Memory is stored in the session document under the 'memory' field.

        Args:
            session_id: Session ID to get memory for

        Returns:
            ConversationMemory instance, or None if session doesn't exist
        """
        session_doc = self.db.sessions.find_one({"_id": session_id})
        if not session_doc:
            return None

        memory_data = session_doc.get("memory")
        if memory_data:
            # Parse existing memory from MongoDB
            return ConversationMemory.from_dict({
                "session_id": session_id,
                **memory_data,
            })

        # No memory yet - create empty one
        return ConversationMemory(session_id=session_id)

    def update_session_memory(
        self,
        session_id: str,
        memory: ConversationMemory
    ) -> None:
        """Update entity memory for a session.

        Stores the memory state in the session document.

        Args:
            session_id: Session ID to update
            memory: ConversationMemory instance to save
        """
        # Convert to dict, excluding session_id (redundant)
        memory_dict = memory.to_dict()
        memory_dict.pop("session_id", None)

        # Convert datetime objects to MongoDB-compatible format
        if memory_dict.get("created_at"):
            memory_dict["created_at"] = memory.created_at
        if memory_dict.get("updated_at"):
            memory_dict["updated_at"] = memory.updated_at

        self.db.sessions.update_one(
            {"_id": session_id},
            {
                "$set": {
                    "memory": memory_dict,
                    "updated_at": datetime.now(),
                }
            }
        )
        logger.debug(
            "Updated memory for session %s: current_product=%s, history=%s",
            session_id,
            memory.current_product,
            memory.product_history,
        )

    def clear_session_memory(self, session_id: str) -> None:
        """Clear entity memory for a session.

        Called when starting a new chat or clearing conversation.

        Args:
            session_id: Session ID to clear memory for
        """
        self.db.sessions.update_one(
            {"_id": session_id},
            {
                "$unset": {"memory": ""},
                "$set": {"updated_at": datetime.now()},
            }
        )
        logger.info("Cleared memory for session %s", session_id)

    # ==================== CONVERSATION SUMMARIES ====================

    def save_summary(
        self,
        session_id: str,
        user_id: str,
        summary_text: str,
        turn_count: int,
        products_discussed: List[str],
        current_product: Optional[str],
        tokens_input: int = 0,
        tokens_output: int = 0,
        cost_usd: float = 0.0,
        latency_ms: int = 0,
        previous_summary: Optional[str] = None,
    ) -> str:
        """Save a conversation summary to the summaries collection.

        Creates a record for analytics, debugging, and potential future training.

        Args:
            session_id: Session this summary belongs to
            user_id: User who owns the session
            summary_text: LLM-generated summary
            turn_count: Turn count when summary was generated
            products_discussed: Products mentioned in summarized turns
            current_product: Current product at time of summarization
            tokens_input: Input tokens used for summarization
            tokens_output: Output tokens generated
            cost_usd: Cost of summarization
            latency_ms: Latency of summarization
            previous_summary: Previous summary if recursive

        Returns:
            ID of the created summary record
        """
        summary_id = str(uuid.uuid4())

        record = ConversationSummaryRecord(
            id=summary_id,
            session_id=session_id,
            user_id=user_id,
            summary_text=summary_text,
            previous_summary=previous_summary,
            turn_count=turn_count,
            products_discussed=products_discussed,
            current_product=current_product,
            tokens_input=tokens_input,
            tokens_output=tokens_output,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
        )

        doc = record.model_dump()
        doc["_id"] = summary_id

        self.db.summaries.insert_one(doc)

        logger.info(
            "Saved summary for session %s: turn=%d, tokens=%d, cost=$%.6f",
            session_id,
            turn_count,
            tokens_input + tokens_output,
            cost_usd,
        )

        return summary_id

    def get_session_summaries(
        self,
        session_id: str,
    ) -> List[ConversationSummaryRecord]:
        """Get all summaries for a session.

        Args:
            session_id: Session to get summaries for

        Returns:
            List of summary records ordered by turn count
        """
        cursor = self.db.summaries.find(
            {"session_id": session_id}
        ).sort("turn_count", 1)

        summaries = []
        for doc in cursor:
            doc["id"] = doc.pop("_id")
            summaries.append(ConversationSummaryRecord(**doc))

        return summaries

    def get_summary_analytics(
        self,
        days: int = 7,
    ) -> Dict[str, Any]:
        """Get analytics on summarization usage.

        Args:
            days: Number of days to look back

        Returns:
            Dictionary with summarization metrics
        """
        cutoff_date = datetime.now() - timedelta(days=days)

        pipeline = [
            {"$match": {"created_at": {"$gt": cutoff_date}}},
            {
                "$group": {
                    "_id": None,
                    "total_summaries": {"$sum": 1},
                    "total_tokens": {"$sum": {"$add": ["$tokens_input", "$tokens_output"]}},
                    "total_cost": {"$sum": "$cost_usd"},
                    "avg_latency": {"$avg": "$latency_ms"},
                    "unique_sessions": {"$addToSet": "$session_id"},
                }
            }
        ]

        result = list(self.db.summaries.aggregate(pipeline))
        metrics = result[0] if result else {}

        return {
            "total_summaries": metrics.get("total_summaries", 0),
            "total_tokens": metrics.get("total_tokens", 0),
            "total_cost_usd": round(metrics.get("total_cost") or 0, 6),
            "avg_latency_ms": round(metrics.get("avg_latency") or 0, 0),
            "unique_sessions": len(metrics.get("unique_sessions", [])),
        }

    # ==================== ANALYTICS ====================

    def get_analytics_summary(
        self,
        user_id: Optional[str] = None,
        days: int = 7
    ) -> Dict[str, Any]:
        """Get analytics summary for dashboards."""
        cutoff_date = datetime.now() - timedelta(days=days)

        match_stage: Dict[str, Any] = {"question.asked_at": {"$gt": cutoff_date}}
        if user_id:
            match_stage["user_id"] = user_id

        # Aggregate metrics
        pipeline = [
            {"$match": match_stage},
            {
                "$group": {
                    "_id": None,
                    "total_messages": {"$sum": 1},
                    "avg_confidence": {"$avg": "$analytics.final_confidence"},
                    "avg_latency": {"$avg": "$analytics.latency_ms"},
                    "total_tokens": {"$sum": "$analytics.tokens.total"},
                    "total_cost": {"$sum": "$analytics.cost_usd"},
                    "helpful_count": {
                        "$sum": {"$cond": [{"$eq": ["$feedback.rating", "helpful"]}, 1, 0]}
                    },
                    "not_helpful_count": {
                        "$sum": {"$cond": [{"$eq": ["$feedback.rating", "not_helpful"]}, 1, 0]}
                    },
                }
            }
        ]

        result = list(self.db.messages.aggregate(pipeline))
        metrics = result[0] if result else {}

        # Intent breakdown
        intent_pipeline = [
            {"$match": {**match_stage, "analytics.query_intent": {"$ne": None}}},
            {"$group": {"_id": "$analytics.query_intent", "count": {"$sum": 1}}},
            {"$sort": {"count": -1}}
        ]
        intent_results = list(self.db.messages.aggregate(intent_pipeline))
        intent_breakdown = {r["_id"]: r["count"] for r in intent_results}

        return {
            "total_messages": metrics.get("total_messages", 0),
            "avg_confidence": round(metrics.get("avg_confidence") or 0, 2),
            "avg_latency_ms": round(metrics.get("avg_latency") or 0, 0),
            "total_tokens": metrics.get("total_tokens", 0),
            "total_cost_usd": round(metrics.get("total_cost") or 0, 4),
            "helpful_count": metrics.get("helpful_count", 0),
            "not_helpful_count": metrics.get("not_helpful_count", 0),
            "intent_breakdown": intent_breakdown,
        }


# Singleton accessor
_store_instance: Optional[SessionStore] = None


def get_session_store() -> SessionStore:
    """Get or create singleton SessionStore instance."""
    global _store_instance
    if _store_instance is None:
        _store_instance = SessionStore()
    return _store_instance
