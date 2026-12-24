# LangGraph Agentic RAG Implementation Plan

## Overview

Transform the current linear RAG pipeline into an agentic system using LangGraph that can:
- Intelligently route queries to the right retrieval strategy
- Self-correct on low confidence responses
- Validate and fix citations
- Handle multi-turn conversations with memory

---

## Architecture

```
                                    ┌─────────────────────────────────────┐
                                    │         LANGGRAPH AGENT             │
                                    │                                     │
┌──────────┐                        │  ┌─────────────┐                    │
│  User    │───────────────────────►│  │  CLASSIFY   │                    │
│  Query   │                        │  │   NODE      │                    │
└──────────┘                        │  └──────┬──────┘                    │
                                    │         │                           │
                                    │         ▼                           │
                                    │  ┌─────────────┐                    │
                                    │  │   ROUTE     │                    │
                                    │  │   NODE      │                    │
                                    │  └──────┬──────┘                    │
                                    │         │                           │
                                    │    ┌────┴────┬────────┐             │
                                    │    ▼         ▼        ▼             │
                                    │ ┌─────┐  ┌─────┐  ┌─────┐           │
                                    │ │Brand│  │Prod │  │Tech │           │
                                    │ │ RAG │  │ RAG │  │ RAG │           │
                                    │ └──┬──┘  └──┬──┘  └──┬──┘           │
                                    │    └────┬────┴───────┘              │
                                    │         ▼                           │
                                    │  ┌─────────────┐                    │
                                    │  │  EVALUATE   │◄────────┐          │
                                    │  │ CONFIDENCE  │         │          │
                                    │  └──────┬──────┘         │          │
                                    │         │                │          │
                                    │    Low  │  High          │          │
                                    │    ┌────┴────┐           │          │
                                    │    ▼         ▼           │          │
                                    │ ┌─────┐  ┌─────────┐     │          │
                                    │ │RETRY│  │GENERATE │     │          │
                                    │ │NODE │  │ NODE    │     │          │
                                    │ └──┬──┘  └────┬────┘     │          │
                                    │    │          ▼          │          │
                                    │    │   ┌─────────────┐   │          │
                                    │    │   │  VALIDATE   │   │          │
                                    │    │   │  CITATIONS  │   │          │
                                    │    │   └──────┬──────┘   │          │
                                    │    │          │          │          │
                                    │    │     Valid│ Invalid  │          │
                                    │    │          │    └─────┘          │
                                    │    │          ▼                     │
                                    │    │   ┌─────────────┐              │
                                    │    └──►│   OUTPUT    │              │
                                    │        │    NODE     │              │
                                    │        └─────────────┘              │
                                    │                                     │
                                    └─────────────────────────────────────┘
```

---

## State Schema

```python
from typing import TypedDict, Annotated, Sequence
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    """State that flows through the graph."""

    # Input
    query: str
    user_id: str
    persona: str  # "dealer" or "internal"
    session_id: str

    # Classification
    query_type: str  # brand_overview, product_specific, technical, etc.
    detected_product: str | None
    classification_confidence: float

    # Retrieval
    retrieved_chunks: list[dict]
    retrieval_confidence: float
    retrieval_strategy: str  # "semantic", "hybrid", "keyword"

    # Generation
    generated_response: str
    llm_confidence: float
    citations: list[dict]

    # Validation
    citations_valid: bool
    validation_errors: list[str]

    # Control flow
    retry_count: int
    max_retries: int
    should_escalate: bool  # True = "I don't know" response

    # Output
    final_response: str
    final_confidence: float
    metadata: dict
```

---

## Graph Nodes

### 1. Classify Node
```python
def classify_node(state: AgentState) -> AgentState:
    """Classify the query intent using LLM."""
    classifier = get_query_classifier()
    result = classifier.classify(state["query"])

    return {
        **state,
        "query_type": result.query_type.value,
        "detected_product": result.product_name,
        "classification_confidence": result.confidence,
    }
```

### 2. Route Node (Conditional Edge)
```python
def route_by_query_type(state: AgentState) -> str:
    """Route to appropriate retrieval strategy."""
    query_type = state["query_type"]

    if query_type == "brand_overview":
        return "brand_rag"
    elif query_type in ["product_specific", "product_comparison"]:
        return "product_rag"
    elif query_type in ["technical", "warranty"]:
        return "technical_rag"
    else:
        return "hybrid_rag"
```

### 3. Retrieval Nodes
```python
def brand_rag_node(state: AgentState) -> AgentState:
    """Retrieve brand/overview information - prioritize brochure docs."""
    search = get_hybrid_search()

    # Filter for brochure documents
    results = search.search(
        query=state["query"],
        persona=state["persona"],
        top_k=5,
        boost_doc_types=["brochure"]
    )

    confidence = search.get_retrieval_confidence(
        results,
        query_type=state["query_type"]
    )

    return {
        **state,
        "retrieved_chunks": [r.to_dict() for r in results],
        "retrieval_confidence": confidence,
        "retrieval_strategy": "brand_focused",
    }

def product_rag_node(state: AgentState) -> AgentState:
    """Retrieve product-specific information - prioritize PIS docs."""
    # Similar but boost PIS documents
    ...

def technical_rag_node(state: AgentState) -> AgentState:
    """Retrieve technical/warranty info - prioritize TDS, warranty docs."""
    # Similar but boost technical documents
    ...
```

### 4. Evaluate Confidence Node
```python
def evaluate_confidence_node(state: AgentState) -> AgentState:
    """Check if retrieval confidence is sufficient."""
    confidence = state["retrieval_confidence"]
    threshold = 0.65

    should_retry = confidence < threshold and state["retry_count"] < state["max_retries"]

    return {
        **state,
        "should_escalate": confidence < threshold and not should_retry,
    }

def should_retry(state: AgentState) -> str:
    """Conditional edge: retry or proceed."""
    if state["retrieval_confidence"] < 0.65:
        if state["retry_count"] < state["max_retries"]:
            return "retry"
        else:
            return "escalate"
    return "generate"
```

### 5. Retry Node
```python
def retry_node(state: AgentState) -> AgentState:
    """Try alternative retrieval strategy."""
    strategies = ["hybrid", "semantic_only", "keyword_expanded"]
    current_idx = strategies.index(state.get("retrieval_strategy", "hybrid"))
    next_strategy = strategies[(current_idx + 1) % len(strategies)]

    # Reformulate query if needed
    reformulated = reformulate_query(state["query"], state["query_type"])

    return {
        **state,
        "query": reformulated,
        "retrieval_strategy": next_strategy,
        "retry_count": state["retry_count"] + 1,
    }
```

### 6. Generate Node
```python
def generate_node(state: AgentState) -> AgentState:
    """Generate response using LLM with retrieved context."""
    llm_service = get_llm_service()

    response, confidence, citations = llm_service.generate_with_citations(
        query=state["query"],
        chunks=state["retrieved_chunks"],
        persona=state["persona"],
    )

    return {
        **state,
        "generated_response": response,
        "llm_confidence": confidence,
        "citations": citations,
    }
```

### 7. Validate Citations Node
```python
def validate_citations_node(state: AgentState) -> AgentState:
    """Verify all citations match retrieved chunks."""
    citations = state["citations"]
    chunks = state["retrieved_chunks"]

    errors = []
    for citation in citations:
        # Check if citation source exists in chunks
        if not any(c["product_name"] == citation["source"] for c in chunks):
            errors.append(f"Invalid citation: {citation['source']}")

    return {
        **state,
        "citations_valid": len(errors) == 0,
        "validation_errors": errors,
    }

def citations_valid(state: AgentState) -> str:
    """Conditional edge: valid citations or regenerate."""
    if state["citations_valid"]:
        return "output"
    elif state["retry_count"] < 2:
        return "regenerate"
    else:
        return "output_with_warning"
```

### 8. Output Node
```python
def output_node(state: AgentState) -> AgentState:
    """Prepare final response."""
    combined_confidence = (
        state["retrieval_confidence"] * 0.4 +
        state["llm_confidence"] * 0.6
    )

    if state["should_escalate"]:
        final_response = (
            "I don't have enough information to answer this question confidently. "
            "Please contact Acme Paints support for assistance."
        )
        combined_confidence = 0.0
    else:
        final_response = state["generated_response"]

    return {
        **state,
        "final_response": final_response,
        "final_confidence": combined_confidence,
        "metadata": {
            "query_type": state["query_type"],
            "retrieval_strategy": state["retrieval_strategy"],
            "retry_count": state["retry_count"],
            "citations_valid": state["citations_valid"],
        }
    }
```

---

## Graph Construction

```python
from langgraph.graph import StateGraph, END

def build_rag_agent():
    """Build the agentic RAG graph."""

    # Create graph
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("classify", classify_node)
    workflow.add_node("brand_rag", brand_rag_node)
    workflow.add_node("product_rag", product_rag_node)
    workflow.add_node("technical_rag", technical_rag_node)
    workflow.add_node("hybrid_rag", hybrid_rag_node)
    workflow.add_node("evaluate", evaluate_confidence_node)
    workflow.add_node("retry", retry_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("validate", validate_citations_node)
    workflow.add_node("output", output_node)

    # Set entry point
    workflow.set_entry_point("classify")

    # Add edges
    workflow.add_conditional_edges(
        "classify",
        route_by_query_type,
        {
            "brand_rag": "brand_rag",
            "product_rag": "product_rag",
            "technical_rag": "technical_rag",
            "hybrid_rag": "hybrid_rag",
        }
    )

    # All RAG nodes go to evaluate
    for node in ["brand_rag", "product_rag", "technical_rag", "hybrid_rag"]:
        workflow.add_edge(node, "evaluate")

    # Evaluate decides: retry, escalate, or generate
    workflow.add_conditional_edges(
        "evaluate",
        should_retry,
        {
            "retry": "retry",
            "escalate": "output",
            "generate": "generate",
        }
    )

    # Retry goes back to classify (with reformulated query)
    workflow.add_edge("retry", "classify")

    # Generate goes to validate
    workflow.add_edge("generate", "validate")

    # Validate decides: output or regenerate
    workflow.add_conditional_edges(
        "validate",
        citations_valid,
        {
            "output": "output",
            "regenerate": "generate",
            "output_with_warning": "output",
        }
    )

    # Output is the end
    workflow.add_edge("output", END)

    # Compile
    return workflow.compile()


# Usage
agent = build_rag_agent()

result = agent.invoke({
    "query": "What is the warranty for Calista Ever Clear?",
    "user_id": "dealer_123",
    "persona": "dealer",
    "session_id": "session_abc",
    "retry_count": 0,
    "max_retries": 2,
})

print(result["final_response"])
print(f"Confidence: {result['final_confidence']:.2%}")
```

---

## File Structure

```
src/
├── agent/
│   ├── __init__.py
│   ├── graph.py              # LangGraph definition
│   ├── state.py              # AgentState TypedDict
│   ├── nodes/
│   │   ├── __init__.py
│   │   ├── classify.py       # Query classification
│   │   ├── retrieve.py       # RAG retrieval nodes
│   │   ├── evaluate.py       # Confidence evaluation
│   │   ├── generate.py       # LLM generation
│   │   ├── validate.py       # Citation validation
│   │   └── output.py         # Response formatting
│   └── edges/
│       ├── __init__.py
│       └── routing.py        # Conditional edge functions
```

---

## Implementation Phases

### Phase 1: Core Graph (Priority)
1. Create `AgentState` schema
2. Implement basic nodes (classify, retrieve, generate, output)
3. Build simple graph without retry logic
4. Test end-to-end flow

### Phase 2: Self-Correction
1. Add confidence evaluation node
2. Implement retry logic with query reformulation
3. Add escalation path ("I don't know")
4. Test with low-confidence queries

### Phase 3: Citation Validation
1. Implement citation extraction from LLM response
2. Add validation node
3. Handle regeneration on invalid citations

### Phase 4: Advanced Features
1. Add memory for multi-turn conversations
2. Implement streaming responses
3. Add human-in-the-loop for uncertain queries
4. Integrate with Streamlit UI

---

## Dependencies to Add

```txt
# requirements.txt additions
langgraph>=0.0.40
langchain-core>=0.1.0
```

---

## Integration with Existing Code

The LangGraph agent will **wrap** existing components:
- `QueryClassifier` → Used in classify node
- `HybridSearchService` → Used in retrieval nodes
- `LLMService` → Used in generate node
- RBAC filtering → Applied in retrieval nodes

No need to rewrite existing code - just orchestrate it with LangGraph!

---

## Next Steps

1. [ ] Install LangGraph dependency
2. [ ] Create `src/agent/` directory structure
3. [ ] Implement `AgentState` in `state.py`
4. [ ] Port existing retrieval to retrieval nodes
5. [ ] Build and test basic graph
6. [ ] Add retry/self-correction logic
7. [ ] Integrate with Streamlit UI
8. [ ] Add observability/tracing
