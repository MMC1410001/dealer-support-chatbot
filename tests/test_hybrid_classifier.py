"""Tests for the Hybrid Query Classifier.

Tests rule-based and semantic router classification accuracy.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.retrieval.hybrid_classifier import (
    HybridQueryClassifier,
    QueryIntent,
    get_hybrid_classifier,
)


def test_classifier():
    """Test the hybrid classifier with various query types."""

    print("=" * 60)
    print("HYBRID QUERY CLASSIFIER TEST")
    print("=" * 60)

    # Initialize classifier
    print("\nInitializing classifier...")
    classifier = get_hybrid_classifier()
    print(f"Classifier initialized: {classifier}")

    # Test queries organized by expected intent
    test_cases = [
        # PRICING queries
        ("What is the price of Calista Ever Clear?", QueryIntent.PRICING),
        ("How much does Style Power Bright cost?", QueryIntent.PRICING),
        ("dealer price for One True Vision", QueryIntent.PRICING),
        ("DPL for Allwood Melamine", QueryIntent.PRICING),
        ("MRP of Prime E10", QueryIntent.PRICING),
        ("price list for interior paints", QueryIntent.PRICING),

        # WARRANTY queries
        ("What is the warranty period for Calista?", QueryIntent.WARRANTY),
        ("warranty coverage for exterior paints", QueryIntent.WARRANTY),
        ("how long is the guarantee?", QueryIntent.WARRANTY),
        ("what does the warranty cover?", QueryIntent.WARRANTY),
        ("warranty claim process", QueryIntent.WARRANTY),
        ("is chalking covered under warranty?", QueryIntent.WARRANTY),

        # PIS (Product Information) queries
        ("What are the features of Style Power Bright?", QueryIntent.PIS),
        ("coverage area for One Pure Elegance", QueryIntent.PIS),
        ("how to apply Calista Ever Clear?", QueryIntent.PIS),
        ("drying time for Allwood Melamine", QueryIntent.PIS),
        ("what colors are available in Style?", QueryIntent.PIS),
        ("dilution ratio for exterior paint", QueryIntent.PIS),
        ("benefits of using One True Vision", QueryIntent.PIS),
        ("technical specifications of Calista Neo Star", QueryIntent.PIS),

        # BROCHURE (Brand Overview) queries
        ("What products does Acme Paints offer?", QueryIntent.BROCHURE),
        ("tell me about Acme Paints product range", QueryIntent.BROCHURE),
        ("what are the product families?", QueryIntent.BROCHURE),
        ("brand overview", QueryIntent.BROCHURE),
        ("list of all interior paints", QueryIntent.BROCHURE),
        ("what categories of paints do you have?", QueryIntent.BROCHURE),

        # COMPARISON queries
        ("compare Calista vs Style", QueryIntent.COMPARISON),
        ("difference between One and Calista", QueryIntent.COMPARISON),
        ("which is better, Style or One?", QueryIntent.COMPARISON),
        ("Calista Ever Clear vs Calista Neo Star", QueryIntent.COMPARISON),

        # Edge cases (should still work)
        ("tell me about Calista Ever Clear", QueryIntent.PIS),
        ("Allwood Italian PU details", QueryIntent.PIS),
        ("washable paints available", QueryIntent.BROCHURE),
    ]

    # Run tests
    correct = 0
    total = len(test_cases)
    results = []

    print(f"\nRunning {total} test cases...\n")
    print("-" * 80)

    for query, expected_intent in test_cases:
        result = classifier.classify(query)
        is_correct = result.intent == expected_intent

        if is_correct:
            correct += 1
            status = "PASS"
        else:
            status = "FAIL"

        results.append({
            "query": query,
            "expected": expected_intent.value,
            "actual": result.intent.value,
            "confidence": result.confidence,
            "product": result.product_name,
            "source": result.source,
            "correct": is_correct,
        })

        # Print result
        print(f"[{status}] \"{query[:50]}...\"" if len(query) > 50 else f"[{status}] \"{query}\"")
        if not is_correct:
            print(f"       Expected: {expected_intent.value}, Got: {result.intent.value}")
        print(f"       Confidence: {result.confidence:.2f}, Source: {result.source}, Product: {result.product_name}")

    print("-" * 80)

    # Summary
    accuracy = (correct / total) * 100
    print(f"\n{'=' * 60}")
    print(f"RESULTS: {correct}/{total} correct ({accuracy:.1f}% accuracy)")
    print(f"{'=' * 60}")

    # Show failures
    failures = [r for r in results if not r["correct"]]
    if failures:
        print(f"\nFailed queries ({len(failures)}):")
        for f in failures:
            print(f"  - \"{f['query']}\"")
            print(f"    Expected: {f['expected']}, Got: {f['actual']}")

    # Classification method breakdown
    print("\n" + "=" * 60)
    print("CLASSIFICATION METHOD BREAKDOWN")
    print("=" * 60)
    rule_count = sum(1 for r in results if r["source"] == "rule")
    semantic_count = sum(1 for r in results if r["source"] == "semantic")
    fallback_count = sum(1 for r in results if r["source"] == "fallback")
    print(f"  Rule-based:     {rule_count}/{total} ({rule_count/total*100:.1f}%)")
    print(f"  Semantic:       {semantic_count}/{total} ({semantic_count/total*100:.1f}%)")
    print(f"  Fallback:       {fallback_count}/{total} ({fallback_count/total*100:.1f}%)")

    # Product extraction accuracy
    print("\n" + "=" * 60)
    print("PRODUCT EXTRACTION")
    print("=" * 60)
    products_found = sum(1 for r in results if r["product"])
    queries_with_products = sum(1 for q, _ in test_cases if any(
        p in q.lower() for p in ["calista", "style", "one", "allwood", "alldry", "prime"]
    ))
    print(f"  Products detected: {products_found}/{queries_with_products} queries with product names")

    return accuracy >= 90  # Target: 90% accuracy


if __name__ == "__main__":
    success = test_classifier()
    sys.exit(0 if success else 1)
