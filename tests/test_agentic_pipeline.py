"""Comprehensive tests for the Agentic RAG Pipeline.

Tests the full LangGraph agent with:
- Intent-based routing
- Specialized RAG nodes
- Classification (Rule + Semantic, NO LLM)
- Self-correction
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.agent.graph import run_agent, reset_agent


def test_agentic_pipeline():
    """Test the full agentic RAG pipeline with various query types."""

    print("=" * 70)
    print("AGENTIC RAG PIPELINE TEST")
    print("=" * 70)

    # Reset agent to pick up any changes
    reset_agent()

    # Test cases: (query, expected_query_type, expected_intent)
    test_cases = [
        # Warranty queries -> technical_rag
        ("What is the warranty period?", "warranty", "warranty"),
        ("What does the warranty cover?", "warranty", "warranty"),

        # Product queries -> product_rag
        ("What are the features of Calista Ever Clear?", "product_specific", "pis"),
        ("How to apply Style Power Bright?", "product_specific", "pis"),

        # Brand/overview queries -> brand_rag
        ("What products does Acme Paints have?", "brand_overview", "brochure"),
        ("Tell me about the product families", "brand_overview", "brochure"),

        # Comparison queries -> comparison_rag
        ("Compare Calista vs Style", "product_comparison", "comparison"),

        # Pricing queries -> pricing_rag (may have access issues for dealer)
        ("What is the dealer price?", "pricing", "pricing"),
    ]

    results = []
    passed = 0
    total = len(test_cases)

    print(f"\nRunning {total} test cases...\n")

    for query, expected_type, expected_intent in test_cases:
        print("-" * 70)
        print(f"Query: {query}")

        try:
            result = run_agent(query, persona="dealer")

            query_type = result.get("query_type", "")
            query_intent = result.get("query_intent", "")
            classification_method = result.get("classification_method", "")
            retrieval_strategy = result.get("retrieval_strategy", "")
            final_confidence = result.get("final_confidence", 0)
            response_preview = result.get("final_response", "")[:100]

            # Check if routing is correct
            type_match = query_type == expected_type
            intent_match = query_intent == expected_intent

            if type_match and intent_match:
                status = "PASS"
                passed += 1
            else:
                status = "FAIL"

            results.append({
                "query": query,
                "expected_type": expected_type,
                "expected_intent": expected_intent,
                "actual_type": query_type,
                "actual_intent": query_intent,
                "method": classification_method,
                "strategy": retrieval_strategy,
                "confidence": final_confidence,
                "status": status,
            })

            print(f"  [{status}] Type: {query_type} (expected: {expected_type})")
            print(f"       Intent: {query_intent} (expected: {expected_intent})")
            print(f"       Method: {classification_method}")
            print(f"       Strategy: {retrieval_strategy}")
            print(f"       Confidence: {final_confidence:.2%}")
            print(f"       Response: {response_preview}...")

        except Exception as e:
            print(f"  [ERROR] {e}")
            results.append({
                "query": query,
                "expected_type": expected_type,
                "expected_intent": expected_intent,
                "actual_type": "ERROR",
                "actual_intent": "ERROR",
                "method": "",
                "strategy": "",
                "confidence": 0,
                "status": "ERROR",
            })

    # Summary
    print("\n" + "=" * 70)
    print(f"RESULTS: {passed}/{total} passed ({passed/total*100:.1f}%)")
    print("=" * 70)

    # Show failures
    failures = [r for r in results if r["status"] != "PASS"]
    if failures:
        print("\nFailed/Error cases:")
        for f in failures:
            print(f"  - {f['query']}")
            print(f"    Expected: {f['expected_type']}/{f['expected_intent']}")
            print(f"    Actual: {f['actual_type']}/{f['actual_intent']}")

    # Method breakdown
    print("\n" + "=" * 70)
    print("CLASSIFICATION METHOD BREAKDOWN")
    print("=" * 70)
    methods = {}
    for r in results:
        m = r.get("method", "unknown")
        methods[m] = methods.get(m, 0) + 1
    for method, count in sorted(methods.items()):
        print(f"  {method}: {count}/{total} ({count/total*100:.1f}%)")

    # Strategy breakdown
    print("\n" + "=" * 70)
    print("RETRIEVAL STRATEGY BREAKDOWN")
    print("=" * 70)
    strategies = {}
    for r in results:
        s = r.get("strategy", "unknown")
        strategies[s] = strategies.get(s, 0) + 1
    for strategy, count in sorted(strategies.items()):
        print(f"  {strategy}: {count}/{total}")

    return passed >= total * 0.8  # 80% pass rate


if __name__ == "__main__":
    success = test_agentic_pipeline()
    sys.exit(0 if success else 1)
