"""Streamlit chat interface for Acme Paints Product Bot.

Main entry point for the web application.
Uses LangGraph agentic RAG for intelligent query handling.
Features:
- ChatGPT-style session sidebar
- Full analytics tracking (tokens, cost, latency)
- Feedback UI (thumbs up/down)
- Archive on delete (never hard delete)
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import streamlit as st
import logging
from datetime import datetime, timedelta

from src.config.settings import settings
from src.agent import run_agent
from src.agent.memory.summarizer import get_summarizer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Acme Paints Product Assistant",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================================
# CUSTOM CSS FOR PROFESSIONAL UI - DEMO MODE
# ============================================================================
def apply_custom_css():
    """Apply custom CSS for a polished, professional look."""
    st.markdown("""
    <style>
    /* ===== GLOBAL STYLES ===== */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* ===== SIDEBAR STYLING - LIGHT THEME FOR LOGO VISIBILITY ===== */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f8f9fa 0%, #e9ecef 100%);
        border-right: 1px solid rgba(0,0,0,0.1);
    }

    [data-testid="stSidebar"] .stMarkdown {
        color: #333333;
    }

    [data-testid="stSidebar"] .stMarkdown p {
        color: #555555;
    }

    [data-testid="stSidebar"] h1 {
        color: #1a1a2e !important;
        font-weight: 700;
        letter-spacing: -0.5px;
    }

    [data-testid="stSidebar"] hr {
        border-color: rgba(0,0,0,0.1);
        margin: 1rem 0;
    }

    /* Sidebar title visibility across themes */
    .sidebar-title {
        color: #1a1a2e !important;
        font-weight: 700;
        letter-spacing: -0.2px;
        margin: 0.5rem 0 0.25rem 0;
    }

    /* Sidebar buttons */
    [data-testid="stSidebar"] .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1rem;
        font-weight: 500;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
    }

    [data-testid="stSidebar"] .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4);
    }

    /* ===== MAIN CONTENT AREA ===== */
    .main .block-container {
        padding-top: 2rem;
        max-width: 900px;
    }

    /* ===== CHAT MESSAGES ===== */
    [data-testid="stChatMessage"] {
        background: rgba(255,255,255,0.02);
        border-radius: 16px;
        padding: 1rem;
        margin-bottom: 1rem;
        border: 1px solid rgba(255,255,255,0.05);
    }

    /* User message styling */
    [data-testid="stChatMessage"][data-testid*="user"] {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.1) 0%, rgba(118, 75, 162, 0.1) 100%);
        border: 1px solid rgba(102, 126, 234, 0.2);
    }

    /* ===== CHAT INPUT - CLEAN WHITE THEME ===== */
    [data-testid="stChatInput"] {
        border-radius: 12px !important;
        border: 1px solid #dee2e6 !important;
        background: #ffffff !important;
    }

    [data-testid="stChatInput"]:focus-within {
        border-color: #667eea !important;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.15) !important;
    }

    [data-testid="stChatInput"] textarea {
        color: #1a1a2e !important;
        background: #ffffff !important;
    }

    /* ===== LOADING SPINNER STYLING ===== */
    .loading-text {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 1rem 1.5rem;
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.15) 0%, rgba(118, 75, 162, 0.15) 100%);
        border-radius: 12px;
        border: 1px solid rgba(102, 126, 234, 0.3);
        color: #a8b4ff;
        font-weight: 500;
        animation: pulse-bg 2s ease-in-out infinite;
    }

    @keyframes pulse-bg {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.7; }
    }

    .loading-spinner {
        width: 20px;
        height: 20px;
        border: 3px solid rgba(102, 126, 234, 0.3);
        border-top-color: #667eea;
        border-radius: 50%;
        animation: spin 1s linear infinite;
    }

    @keyframes spin {
        to { transform: rotate(360deg); }
    }
    </style>
    """, unsafe_allow_html=True)


def init_session_state():
    """Initialize session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "persona" not in st.session_state:
        st.session_state.persona = settings.PERSONA_DEALER
    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False
    if "username" not in st.session_state:
        st.session_state.username = ""
    if "use_langgraph" not in st.session_state:
        st.session_state.use_langgraph = True

    # Session store (new Q&A pair storage)
    if "session_store" not in st.session_state:
        try:
            from src.storage.session_store import get_session_store
            st.session_state.session_store = get_session_store()
        except Exception as e:
            logger.warning("Could not initialize session store: %s", e)
            st.session_state.session_store = None

    if "current_session_id" not in st.session_state:
        st.session_state.current_session_id = None
    if "user_db_id" not in st.session_state:
        st.session_state.user_db_id = None

    # Message ID for feedback
    if "last_message_id" not in st.session_state:
        st.session_state.last_message_id = None

    # Conversation memory for contextual follow-ups
    if "conversation_memory" not in st.session_state:
        st.session_state.conversation_memory = None


def _init_user_session(username: str, persona: str):
    """Initialize user and session in database after login."""
    store = st.session_state.session_store
    if not store:
        return

    # Get or create user
    user = store.get_or_create_user(username, persona)
    st.session_state.user_db_id = user.id

    # Check for existing sessions
    existing_sessions = store.get_user_sessions(user.id, limit=1)

    if existing_sessions:
        # Load the most recent session
        latest = existing_sessions[0]
        _load_session(latest.id)
        logger.info("Auto-loaded session %s for user %s", latest.id, username)
    else:
        # Create new session
        session = store.create_session(user.id, persona)
        st.session_state.current_session_id = session.id
        st.session_state.messages = []
        st.session_state.conversation_memory = None  # Fresh memory for new session
        logger.info("Created new session %s for user %s", session.id, username)


def _load_session(session_id: str):
    """Load an existing session from database including entity memory."""
    store = st.session_state.session_store
    if not store:
        return

    qa_pairs = store.get_session_messages(session_id)
    st.session_state.current_session_id = session_id

    # Load entity memory for contextual follow-ups
    memory = store.get_session_memory(session_id)
    if memory:
        st.session_state.conversation_memory = memory.to_dict()
        logger.info(
            "Loaded memory for session %s: current_product=%s",
            session_id,
            memory.current_product,
        )
    else:
        st.session_state.conversation_memory = None

    # Convert Q&A pairs to messages format for chat display
    messages = []
    for qa in qa_pairs:
        # User message
        messages.append({
            "role": "user",
            "content": qa.question.content,
        })
        # Assistant message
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

    st.session_state.messages = messages
    logger.info("Loaded session %s with %d Q&A pairs", session_id, len(qa_pairs))


def _format_session_date(dt: datetime) -> str:
    """Format session date for sidebar display."""
    now = datetime.now()
    diff = now - dt

    if diff < timedelta(hours=1):
        return "Just now"
    elif diff < timedelta(days=1):
        return dt.strftime("%I:%M %p")
    elif diff < timedelta(days=2):
        return "Yesterday"
    elif diff < timedelta(days=7):
        return dt.strftime("%A")
    else:
        return dt.strftime("%b %d")


def login_page():
    """Display login page with quick login buttons for demo."""
    st.markdown("""
    <style>
    .login-container .stButton > button {
        height: auto !important;
        padding: 2rem 1.5rem !important;
        background: rgba(255,255,255,0.03) !important;
        border: 1px solid rgba(255,255,255,0.1) !important;
        border-radius: 12px !important;
    }
    .login-container .stButton > button:hover {
        background: rgba(102, 126, 234, 0.15) !important;
        border-color: rgba(102, 126, 234, 0.4) !important;
    }
    </style>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
        st.markdown("<div style='text-align: center; margin-top: 2rem;'>", unsafe_allow_html=True)
        logo_col1, logo_col2, logo_col3 = st.columns([1, 2, 1])
        with logo_col2:
            st.image("app/assets/acme-paints-paints-seeklogo.png", width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("""
        <div style="text-align: center; margin-bottom: 2.5rem; margin-top: 1rem;">
            <p style="color: rgba(255,255,255,0.5); font-size: 1.1rem; margin-bottom: 0.5rem; font-weight: 400;">Product Knowledge Assistant</p>
            <p style="color: rgba(255,255,255,0.4); font-size: 0.9rem;">Select your access level to continue</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="login-container">', unsafe_allow_html=True)
        btn_col1, btn_col2 = st.columns(2)

        with btn_col1:
            if st.button("Dealer Access\n\nProduct info & specifications", width="stretch", key="dealer_btn"):
                st.session_state.logged_in = True
                st.session_state.username = "user@example.com"
                st.session_state.persona = settings.PERSONA_DEALER
                _init_user_session("user@example.com", settings.PERSONA_DEALER)
                st.rerun()

        with btn_col2:
            if st.button("Internal Access\n\nFull access including pricing", width="stretch", key="internal_btn"):
                st.session_state.logged_in = True
                st.session_state.username = "user@example.com"
                st.session_state.persona = settings.PERSONA_INTERNAL
                _init_user_session("user@example.com", settings.PERSONA_INTERNAL)
                st.rerun()

        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("""
        <div style="padding: 1rem 1.5rem; margin-top: 2rem; text-align: center;">
            <p style="color: rgba(255,255,255,0.35); font-size: 0.8rem; margin: 0;">
                Dealer access is limited to public product information. Internal users can access confidential pricing data.
            </p>
        </div>
        """, unsafe_allow_html=True)


def sidebar():
    """Display sidebar with user info, sessions, and settings."""
    with st.sidebar:
        # Logo
        st.image("app/assets/acme-paints-paints-seeklogo.png", width="stretch")
        st.markdown("""
        <div style="text-align: center; margin-top: 0.3rem; margin-bottom: 0.5rem;">
            <p style="color: #666666; font-size: 0.7rem; text-transform: uppercase; letter-spacing: 1px;">Product Assistant</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")

        # User profile card
        persona_display = "Internal User" if st.session_state.persona == settings.PERSONA_INTERNAL else "Dealer"
        access_color = "#00c853" if st.session_state.persona == settings.PERSONA_INTERNAL else "#667eea"

        st.markdown(f"""
        <div style="
            background: #ffffff;
            padding: 1rem;
            border-radius: 10px;
            border: 1px solid #dee2e6;
            margin-bottom: 1rem;
        ">
            <p style="margin: 0 0 0.3rem 0; color: #1a1a2e; font-weight: 600; font-size: 0.95rem;">{st.session_state.username.split('@')[0].title()}</p>
            <p style="margin: 0 0 0.8rem 0; color: #666666; font-size: 0.75rem;">{st.session_state.username}</p>
            <div style="background: {access_color}15; padding: 0.4rem 0.8rem; border-radius: 4px; border-left: 3px solid {access_color};">
                <span style="color: {access_color}; font-size: 0.8rem; font-weight: 500;">{persona_display}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")

        # Action buttons
        col1, col2 = st.columns(2)
        with col1:
            if st.button("New Chat", width="stretch", help="Start a new conversation"):
                store = st.session_state.session_store
                if store and st.session_state.user_db_id:
                    session = store.create_session(st.session_state.user_db_id, st.session_state.persona)
                    st.session_state.current_session_id = session.id
                st.session_state.messages = []
                st.session_state.conversation_memory = None  # Clear memory for new chat
                st.rerun()
        with col2:
            if st.button("Logout", width="stretch"):
                # Archive empty current session so it doesn't appear after logout
                store = st.session_state.session_store
                current_id = st.session_state.current_session_id
                if store and current_id:
                    session = store.get_session(current_id)
                    if session and session.message_count == 0:
                        store.archive_session(current_id, archived_by="auto-empty")

                st.session_state.logged_in = False
                st.session_state.messages = []
                st.session_state.username = ""
                st.session_state.current_session_id = None
                st.session_state.user_db_id = None
                st.session_state.conversation_memory = None  # Clear memory on logout
                st.rerun()

        st.markdown("---")

        # Session history (ChatGPT-style)
        st.markdown('<div class="sidebar-title">Chat History</div>', unsafe_allow_html=True)

        store = st.session_state.session_store
        if store and st.session_state.user_db_id:
            sessions = store.get_user_sessions(st.session_state.user_db_id, limit=10)

            for session in sessions:
                if session.message_count == 0 and session.id != st.session_state.current_session_id:
                    continue
                is_active = session.id == st.session_state.current_session_id
                title = session.title or "New Chat"
                date_str = _format_session_date(session.updated_at)

                col_btn, col_del = st.columns([5, 1])
                with col_btn:
                    if st.button(
                        f"{title[:25]}..." if len(title) > 25 else title,
                        key=f"session_{session.id}",
                        help=f"{date_str} - {session.message_count} messages",
                        disabled=is_active,
                    ):
                        _load_session(session.id)
                        st.rerun()

                with col_del:
                    if st.button("X", key=f"del_{session.id}", help="Archive chat"):
                        store.archive_session(session.id)
                        if is_active:
                            # Create new session after archiving current
                            new_session = store.create_session(st.session_state.user_db_id, st.session_state.persona)
                            st.session_state.current_session_id = new_session.id
                            st.session_state.messages = []
                        st.rerun()
        else:
            st.caption("No chat history")


def handle_feedback(message_id: str, rating: str, message_index: int):
    """Handle feedback submission.

    Args:
        message_id: The Q&A pair ID in MongoDB
        rating: "helpful" or "not_helpful"
        message_index: Index in st.session_state.messages to update
    """
    store = st.session_state.session_store
    if store and message_id:
        current_rating = None
        if message_index < len(st.session_state.messages):
            current_rating = st.session_state.messages[message_index].get("metadata", {}).get("feedback_rating")

        # Toggle off if the same rating is clicked again
        if current_rating == rating:
            store.update_feedback(message_id, None)
            if message_index < len(st.session_state.messages):
                st.session_state.messages[message_index]["metadata"]["feedback_rating"] = None
            logger.info("Feedback cleared: message=%s", message_id)
            return

        store.update_feedback(message_id, rating)
        # Update the session state directly to ensure it persists across rerun
        if message_index < len(st.session_state.messages):
            st.session_state.messages[message_index]["metadata"]["feedback_rating"] = rating
        logger.info("Feedback recorded: message=%s, rating=%s", message_id, rating)


def _trigger_summarization_if_needed(turn_count: int):
    """Trigger conversation summarization if threshold is reached.

    Called after each response to check if we need to compress history.
    Uses Gemini Flash for cost-efficient summarization (~$0.00016 per call).

    Args:
        turn_count: Current number of Q&A turns in the conversation
    """
    store = st.session_state.session_store
    if not store or not st.session_state.current_session_id:
        return

    # Get current memory
    memory_dict = st.session_state.conversation_memory
    if not memory_dict:
        return

    from src.storage.models import ConversationMemory
    memory = ConversationMemory.from_dict(memory_dict)

    # Check if summarization is needed
    summarizer = get_summarizer()
    if not summarizer.should_summarize(memory, turn_count):
        return

    logger.info(
        "Triggering summarization at turn %d (last summary at turn %d)",
        turn_count,
        memory.last_summary_turn,
    )

    # Get conversation history for summarization
    history_items = store.get_conversation_history_for_llm(
        st.session_state.current_session_id,
        max_turns=10  # Get more context for summarization
    )
    conversation_history = [item.to_dict() for item in history_items]

    # Generate summary
    result = summarizer.summarize(memory, conversation_history, turn_count)

    if result.get("error"):
        logger.warning("Summarization failed: %s", result["error"])
        return

    # Update memory with summary
    memory.update_summary(
        summary=result["summary"],
        turn_count=turn_count,
        cost_usd=result["cost_usd"],
    )

    # Persist updated memory to MongoDB
    store.update_session_memory(
        st.session_state.current_session_id,
        memory,
    )

    # Save summary record for analytics
    store.save_summary(
        session_id=st.session_state.current_session_id,
        user_id=st.session_state.user_db_id,
        summary_text=result["summary"],
        turn_count=turn_count,
        products_discussed=memory.product_history,
        current_product=memory.current_product,
        tokens_input=result["tokens"]["prompt"],
        tokens_output=result["tokens"]["completion"],
        cost_usd=result["cost_usd"],
        latency_ms=result["latency_ms"],
        previous_summary=memory_dict.get("conversation_summary"),
    )

    # Update session state
    st.session_state.conversation_memory = memory.to_dict()

    logger.info(
        "Summarization complete: turn=%d, tokens=%d, cost=$%.6f",
        turn_count,
        result["tokens"]["total"],
        result["cost_usd"],
    )


def chat_interface():
    """Display chat interface with feedback buttons."""
    # Header
    st.image("app/assets/acme-paints-paints-seeklogo.png", width=200)
    st.markdown("""
    <p style="color: rgba(255,255,255,0.5); font-size: 0.9rem; margin-top: -0.5rem; margin-bottom: 1.5rem;">
        Ask about products, specifications, pricing, and more
    </p>
    """, unsafe_allow_html=True)

    # Display chat history
    for i, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if message["role"] == "assistant":
                # Citations
                if message.get("citations"):
                    with st.expander("Sources"):
                        for citation in message["citations"]:
                            st.markdown(f"- {citation}")

                # Feedback buttons
                message_id = message.get("message_id")
                current_rating = message.get("metadata", {}).get("feedback_rating")

                if message_id:
                    fb_col1, fb_col2, fb_col3 = st.columns([1, 1, 10])
                    with fb_col1:
                        if st.button(
                            "✓ 👍" if current_rating == "helpful" else "👍",
                            key=f"helpful_{i}",
                            help="This was helpful"
                        ):
                            handle_feedback(message_id, "helpful", i)
                            st.rerun()
                    with fb_col2:
                        if st.button(
                            "✓ 👎" if current_rating == "not_helpful" else "👎",
                            key=f"not_helpful_{i}",
                            help="This wasn't helpful"
                        ):
                            handle_feedback(message_id, "not_helpful", i)
                            st.rerun()

    # Welcome message if empty
    if not st.session_state.messages:
        st.markdown("""
        <div style="text-align: center; padding: 3rem 2rem; margin: 2rem 0;">
            <h2 style="color: #ffffff; margin-bottom: 0.8rem; font-weight: 600;">Welcome</h2>
            <p style="color: rgba(255,255,255,0.5); max-width: 500px; margin: 0 auto 2rem; font-size: 1rem;">
                Get answers about product information, specifications, applications, pricing, and warranty details.
            </p>
            <div style="display: flex; flex-wrap: wrap; gap: 10px; justify-content: center; max-width: 600px; margin: 0 auto;">
                <span style="background: rgba(255,255,255,0.05); color: rgba(255,255,255,0.7); padding: 10px 18px; border-radius: 6px; font-size: 0.85rem; border: 1px solid rgba(255,255,255,0.1);">
                    "What products does Acme Paints offer?"
                </span>
                <span style="background: rgba(255,255,255,0.05); color: rgba(255,255,255,0.7); padding: 10px 18px; border-radius: 6px; font-size: 0.85rem; border: 1px solid rgba(255,255,255,0.1);">
                    "Tell me about Calista Ever Clear"
                </span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Chat input
    if prompt := st.chat_input("Ask about Acme Paints products..."):
        # Add user message to display
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate response
        with st.chat_message("assistant"):
            import time
            start_time = time.time()

            # Show loading spinner
            spinner = st.empty()
            spinner.markdown("""
            <div class="loading-text">
                <div class="loading-spinner"></div>
                <span>Searching knowledge base and generating response...</span>
            </div>
            """, unsafe_allow_html=True)

            try:
                # Get conversation history
                conversation_history = []
                if st.session_state.current_session_id and st.session_state.session_store:
                    history_items = st.session_state.session_store.get_conversation_history_for_llm(
                        st.session_state.current_session_id,
                        max_turns=3
                    )
                    conversation_history = [item.to_dict() for item in history_items]

                # Get entity memory for contextual follow-ups
                conversation_memory = st.session_state.conversation_memory

                # Run agent with memory
                result = run_agent(
                    query=prompt,
                    persona=st.session_state.persona,
                    session_id=st.session_state.current_session_id or "",
                    conversation_history=conversation_history,
                    conversation_memory=conversation_memory,
                )

                # Update entity memory from result
                if result.get("conversation_memory"):
                    st.session_state.conversation_memory = result["conversation_memory"]
                    # Persist to MongoDB
                    if st.session_state.session_store and st.session_state.current_session_id:
                        from src.storage.models import ConversationMemory
                        updated_memory = ConversationMemory.from_dict(result["conversation_memory"])
                        st.session_state.session_store.update_session_memory(
                            st.session_state.current_session_id,
                            updated_memory,
                        )

                total_time = time.time() - start_time
                latency_ms = int(total_time * 1000)

                # Clear spinner
                spinner.empty()

                # Display response
                st.markdown(result["final_response"])

                # Display citations
                citations = result.get("citations", [])
                if citations:
                    with st.expander("Sources"):
                        for citation in citations:
                            st.markdown(f"- {citation}")

                # Build sources for storage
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

                # Build analytics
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
                    "latency_ms": latency_ms,
                    "tokens": result.get("tokens", {}),
                    "cost_usd": result.get("cost_usd", 0),  # LLM cost
                    # Embedding cost tracking
                    "embedding_tokens": result.get("embedding_tokens", 0),
                    "embedding_cost_usd": result.get("embedding_cost_usd", 0),
                    "retry_count": result.get("retry_count", 0),
                    # Latency breakdown
                    "latency_breakdown": {
                        "embedding_ms": result.get("embedding_latency_ms", 0),
                        "retrieval_ms": result.get("retrieval_latency_ms", 0),
                        "llm_ms": result.get("llm_latency_ms", 0),
                    },
                }

                # Store Q&A pair
                message_id = None
                turn_count = 0
                store = st.session_state.session_store
                if store and st.session_state.current_session_id:
                    qa_pair = store.add_qa_pair(
                        session_id=st.session_state.current_session_id,
                        user_id=st.session_state.user_db_id,
                        persona=st.session_state.persona,
                        question_content=prompt,
                        response_content=result["final_response"],
                        sources=sources,
                        analytics=analytics,
                    )
                    message_id = qa_pair.id
                    turn_count = qa_pair.message_index + 1  # 0-indexed to 1-indexed

                    # Trigger summarization if needed (after 5 turns)
                    _trigger_summarization_if_needed(turn_count)

                # Add to chat history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["final_response"],
                    "message_id": message_id,
                    "citations": citations,
                    "metadata": {
                        "query_type": result.get("query_type"),
                        "confidence": result.get("final_confidence"),
                        "feedback_rating": None,
                    },
                })

                # Show feedback buttons for the newly added message
                if message_id:
                    new_msg_index = len(st.session_state.messages) - 1
                    fb_col1, fb_col2, fb_col3 = st.columns([1, 1, 10])
                    with fb_col1:
                        if st.button("👍", key="helpful_new", help="This was helpful"):
                            handle_feedback(message_id, "helpful", new_msg_index)
                            st.rerun()
                    with fb_col2:
                        if st.button("👎", key="not_helpful_new", help="This wasn't helpful"):
                            handle_feedback(message_id, "not_helpful", new_msg_index)
                            st.rerun()

            except Exception as e:
                spinner.empty()
                logger.error("Agent failed: %s", e)
                st.error(f"Error: {e}")


def main():
    """Main application entry point."""
    apply_custom_css()
    init_session_state()

    if not st.session_state.logged_in:
        login_page()
    else:
        sidebar()
        chat_interface()


if __name__ == "__main__":
    main()
