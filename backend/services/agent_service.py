import logging
from typing import Dict, List, Optional
from src.agent import run_agent
from src.storage.session_store import get_session_store
from src.storage.models import ConversationMemory

logger = logging.getLogger(__name__)


class AgentService:
    def __init__(self):
        self.session_store = get_session_store()

    def process_query(
        self,
        query: str,
        user_id: str,
        persona: str,
        session_id: str
    ) -> Dict:
        try:
            conversation_history = []
            if session_id:
                history_items = self.session_store.get_conversation_history_for_llm(
                    session_id,
                    max_turns=3
                )
                conversation_history = [item.to_dict() for item in history_items]

            conversation_memory = None
            memory = self.session_store.get_session_memory(session_id)
            if memory:
                conversation_memory = memory.to_dict()
                logger.info(
                    f"Loaded memory for session {session_id}: current_product={memory.current_product}"
                )

            result = run_agent(
                query=query,
                persona=persona,
                session_id=session_id,
                conversation_history=conversation_history,
                conversation_memory=conversation_memory,
            )

            if result.get("conversation_memory"):
                updated_memory = ConversationMemory.from_dict(result["conversation_memory"])
                self.session_store.update_session_memory(
                    session_id,
                    updated_memory,
                )

            sources = []
            for chunk in result.get("retrieved_chunks", []):
                sources.append({
                    "chunk_id": chunk.get("chunk_id"),
                    "product_name": chunk.get("product_name"),
                    "doc_type": chunk.get("document_type"),
                    "page": chunk.get("page_number"),
                    "score": chunk.get("score"),
                    "text_snippet": chunk.get("text", "")[:200] if chunk.get("text") else None,
                })

            analytics = {
                "query_type": result.get("query_type"),
                "query_intent": result.get("query_intent"),
                "detected_product": result.get("detected_product"),
                "detected_product_family": result.get("detected_product_family"),
                "classification_method": result.get("classification_method"),
                "classification_confidence": result.get("classification_confidence"),
                "retrieval_strategy": result.get("retrieval_strategy"),
                "retrieval_confidence": result.get("retrieval_confidence"),
                "chunks_retrieved": len(result.get("retrieved_chunks", [])),
                "llm_model": result.get("llm_model"),
                "llm_confidence": result.get("llm_confidence"),
                "final_confidence": result.get("final_confidence"),
                "tokens": result.get("tokens", {}),
                "cost_usd": result.get("cost_usd", 0),
                "embedding_tokens": result.get("embedding_tokens", 0),
                "embedding_cost_usd": result.get("embedding_cost_usd", 0),
                "retry_count": result.get("retry_count", 0),
            }

            message_id = None
            if session_id:
                qa_pair = self.session_store.add_qa_pair(
                    session_id=session_id,
                    user_id=user_id,
                    persona=persona,
                    question_content=query,
                    response_content=result["final_response"],
                    sources=sources,
                    analytics=analytics,
                )
                message_id = qa_pair.id

            return {
                "response": result["final_response"],
                "confidence": result.get("final_confidence", 0.0),
                "citations": result.get("citations", []),
                "message_id": message_id,
                "metadata": {
                    "query_type": result.get("query_type"),
                    "confidence": result.get("final_confidence"),
                    "cost_usd": result.get("cost_usd", 0),
                }
            }

        except Exception as e:
            logger.error(f"Agent processing failed: {e}")
            raise


_agent_service_instance = None


def get_agent_service() -> AgentService:
    global _agent_service_instance
    if _agent_service_instance is None:
        _agent_service_instance = AgentService()
    return _agent_service_instance
