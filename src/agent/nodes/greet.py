"""Greeting node for short-circuiting small talk."""

import logging
import random

from src.agent.state import AgentState

logger = logging.getLogger(__name__)

_RESPONSES = {
    "greeting": [
        "Hi! I can help with Acme Paints product information. Ask about a product, features, warranty, or pricing.",
        "Hello! Tell me which Acme Paints product you’re interested in, or ask about features, warranty, or pricing.",
        "Hey! I’m here to help with Acme Paints paints. What product or info do you need?",
    ],
    "thanks": [
        "You're welcome! If you need Acme Paints product details, just ask.",
        "Happy to help. Let me know if you need product info, pricing, or warranty details.",
        "Anytime! Ask me about any Acme Paints product when you're ready.",
    ],
    "goodbye": [
        "Goodbye! If you need Acme Paints product info later, I’m here.",
        "See you! Reach out anytime for Acme Paints product details.",
        "Thanks for stopping by. I’m here if you need product info later.",
    ],
    "ack": [
        "Got it. If you want product details, ask anytime.",
        "Understood. Let me know if you need Acme Paints product info.",
        "Okay! I can help with product features, warranty, or pricing.",
    ],
    "gibberish": [
        "I didn’t catch that. Could you rephrase your question about Acme Paints products?",
        "Sorry, I couldn’t understand that. Please ask a clear question about a product or feature.",
        "I’m not sure I understood. Try rephrasing your question about Acme Paints paints.",
    ],
}


def greet_node(state: AgentState) -> dict:
    """Return a friendly response for greetings/thanks/goodbye/gibberish."""
    label = state.get("query_intent") or "greeting"
    if label not in _RESPONSES:
        label = "greeting"

    response = random.choice(_RESPONSES[label])

    log_entries = [
        "-" * 40,
        "NODE: GREET",
        "-" * 40,
        f"Small-talk Type: {label}",
        "",
    ]

    logger.info("Greeting response returned (type=%s)", label)

    return {
        "generated_response": response,
        "retrieval_confidence": 1.0,
        "llm_confidence": 1.0,
        "citations": [],
        "should_escalate": False,
        "current_node": "greet",
        "pipeline_log": state.get("pipeline_log", []) + log_entries,
    }
