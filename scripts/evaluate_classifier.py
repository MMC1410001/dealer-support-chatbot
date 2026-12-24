"""Classification evaluation script for Acme Paints RAG bot.

Comprehensive test suite to validate query classification accuracy.
Run with: python scripts/evaluate_classifier.py
"""

import json
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional, List
import sys
sys.path.insert(0, '.')

from src.retrieval.hybrid_classifier import get_hybrid_classifier, QueryIntent


@dataclass
class TestCase:
    query: str
    expected_intent: str
    expected_product: Optional[str] = None
    expected_family: Optional[str] = None
    expected_families: Optional[List[str]] = None  # For comparison
    difficulty: str = "easy"
    category: str = "direct"
    notes: str = ""


# ============================================================================
# GOLDEN DATASET - 120+ test cases covering all scenarios
# ============================================================================

GOLDEN_DATASET = [
    # ====================================================================
    # PRICING (15 cases)
    # ====================================================================
    TestCase("What is the dealer price of Calista Ever Clear?", "pricing", "calista ever clear", "calista", difficulty="easy"),
    TestCase("DPL for Style Power Bright", "pricing", "style power bright", "style", difficulty="easy"),
    TestCase("How much does One True Life cost?", "pricing", "one true life", "one", difficulty="easy"),
    TestCase("MRP of Allwood Melamine", "pricing", "allwood melamine", "allwood", difficulty="easy"),
    TestCase("Price list for exterior paints", "pricing", difficulty="medium"),
    TestCase("Cost per liter", "pricing", difficulty="medium"),
    TestCase("What is the rate?", "pricing", difficulty="hard"),
    TestCase("Pricing details", "pricing", difficulty="medium"),
    TestCase("How expensive is Calista?", "pricing", expected_family="calista", difficulty="medium"),
    TestCase("Dealer rate for Style", "pricing", expected_family="style", difficulty="medium"),
    TestCase("Wholesale price", "pricing", difficulty="hard"),
    TestCase("Show me prices", "pricing", difficulty="medium"),
    TestCase("What does it cost?", "pricing", difficulty="hard"),
    TestCase("Price of 20 liter pack", "pricing", difficulty="medium"),
    TestCase("How much for One True Vision?", "pricing", "one true vision", "one", difficulty="easy"),

    # ====================================================================
    # WARRANTY (15 cases)
    # ====================================================================
    TestCase("What is the warranty for Calista Ever Clear?", "warranty", "calista ever clear", "calista", difficulty="easy"),
    TestCase("How many years guarantee?", "warranty", difficulty="easy"),
    TestCase("Warranty coverage", "warranty", difficulty="easy"),
    TestCase("How to claim warranty?", "warranty", difficulty="easy"),
    TestCase("What does warranty cover?", "warranty", difficulty="easy"),
    TestCase("Warranty terms", "warranty", difficulty="easy"),
    TestCase("Is peeling covered under warranty?", "warranty", difficulty="medium"),
    TestCase("Warranty exclusions", "warranty", difficulty="medium"),
    TestCase("Guarantee period for Calista", "warranty", expected_family="calista", difficulty="easy"),
    TestCase("Warranty document", "warranty", difficulty="medium"),
    TestCase("Chalking warranty", "warranty", difficulty="medium"),
    TestCase("Years of warranty for One", "warranty", expected_family="one", difficulty="easy"),
    TestCase("What is not covered?", "warranty", difficulty="medium"),
    TestCase("Claim process", "warranty", difficulty="medium"),
    TestCase("How long is the guarantee?", "warranty", difficulty="easy"),

    # ====================================================================
    # PIS - Product Info Sheets (20 cases)
    # ====================================================================
    TestCase("Features of Calista Ever Clear", "pis", "calista ever clear", "calista", difficulty="easy"),
    TestCase("How to apply Style Power Bright?", "pis", "style power bright", "style", difficulty="easy"),
    TestCase("Coverage area of One Pure Elegance", "pis", "one pure elegance", "one", difficulty="easy"),
    TestCase("Drying time for Calista Neo Star", "pis", "calista neo star", "calista", difficulty="easy"),
    TestCase("What is the dilution ratio?", "pis", difficulty="easy"),
    TestCase("Colors available in Calista", "pis", expected_family="calista", difficulty="easy"),
    TestCase("Shades for One True Vision", "pis", "one true vision", "one", difficulty="easy"),
    TestCase("Surface preparation", "pis", difficulty="medium"),
    TestCase("Recoating time", "pis", difficulty="medium"),
    TestCase("Is Calista washable?", "pis", expected_family="calista", difficulty="medium"),
    TestCase("Application method", "pis", difficulty="easy"),
    TestCase("How much area does 1 liter cover?", "pis", difficulty="medium"),
    TestCase("Finish types available", "pis", difficulty="medium"),
    TestCase("Specifications of One Pure Legend", "pis", "one pure legend", "one", difficulty="easy"),
    TestCase("Benefits of Calista Ever Wash", "pis", "calista ever wash", "calista", difficulty="easy"),
    TestCase("Matt or gloss finish?", "pis", difficulty="medium"),
    TestCase("VOC content", "pis", difficulty="medium"),
    TestCase("What surfaces can I use it on?", "pis", difficulty="medium"),
    TestCase("Available shades", "pis", difficulty="easy"),
    TestCase("What colors are available?", "pis", difficulty="easy"),

    # ====================================================================
    # BROCHURE - Product Range Overview (15 cases)
    # ====================================================================
    TestCase("What products does Acme Paints offer?", "brochure", expected_family="acme_paints", difficulty="easy"),
    TestCase("Tell me about the Calista range", "brochure", expected_family="calista", difficulty="easy"),
    TestCase("List all Style products", "brochure", expected_family="style", difficulty="easy"),
    TestCase("What is Acme Paints?", "brochure", expected_family="acme_paints", difficulty="easy"),
    TestCase("Product families available", "brochure", difficulty="easy"),
    TestCase("Interior paint options", "brochure", difficulty="medium"),
    TestCase("Exterior paint range", "brochure", difficulty="medium"),
    TestCase("Premium paint products", "brochure", difficulty="medium"),
    TestCase("Paint categories", "brochure", difficulty="easy"),
    TestCase("Overview of Acme Paints", "brochure", expected_family="acme_paints", difficulty="easy"),
    TestCase("Waterproofing solutions", "brochure", difficulty="medium"),
    TestCase("Wood finish products", "brochure", difficulty="medium"),
    TestCase("Show me Calista products", "brochure", expected_family="calista", difficulty="easy"),
    TestCase("Alldry product range", "brochure", expected_family="alldry", difficulty="easy"),
    TestCase("What paints are available?", "brochure", difficulty="medium"),

    # ====================================================================
    # COMPARISON (15 cases)
    # ====================================================================
    TestCase("Compare Calista Ever Clear vs One True Life", "comparison", expected_families=["calista", "one"], difficulty="easy"),
    TestCase("Difference between Calista and Style", "comparison", expected_families=["calista", "style"], difficulty="easy"),
    TestCase("Which is better - One or Calista?", "comparison", expected_families=["one", "calista"], difficulty="easy"),
    TestCase("Calista vs Style", "comparison", expected_families=["calista", "style"], difficulty="easy"),
    TestCase("Compare interior paint options", "comparison", difficulty="medium"),
    TestCase("Difference between matt and gloss", "comparison", difficulty="medium"),
    TestCase("One True Vision versus One Pure Elegance", "comparison", expected_families=["one"], difficulty="easy"),
    TestCase("Better coverage - Calista or Style?", "comparison", expected_families=["calista", "style"], difficulty="medium"),
    TestCase("Premium vs economy", "comparison", difficulty="medium"),
    TestCase("Compare Allwood products", "comparison", expected_family="allwood", difficulty="medium"),
    TestCase("Which one should I choose between Calista and One?", "comparison", expected_families=["calista", "one"], difficulty="medium"),
    TestCase("Is Calista better than Style?", "comparison", expected_families=["calista", "style"], difficulty="medium"),
    TestCase("One vs Calista", "comparison", expected_families=["one", "calista"], difficulty="easy"),
    TestCase("What is the difference between Calista Ever Clear and Ever Wash?", "comparison", expected_family="calista", difficulty="medium"),
    TestCase("Compare One and Style families", "comparison", expected_families=["one", "style"], difficulty="easy"),

    # ====================================================================
    # AMBIGUOUS QUERIES (20 cases) - These test edge cases
    # ====================================================================
    TestCase("Tell me about Calista Ever Clear", "pis", "calista ever clear", "calista", difficulty="hard", category="ambiguous", notes="Specific product = PIS"),
    TestCase("Tell me about Calista", "brochure", expected_family="calista", difficulty="hard", category="ambiguous", notes="Family only = BROCHURE"),
    TestCase("Calista information", "brochure", expected_family="calista", difficulty="hard", category="ambiguous"),
    TestCase("One True Life details", "pis", "one true life", "one", difficulty="hard", category="ambiguous"),
    TestCase("Calista Ever Clear", "pis", "calista ever clear", "calista", difficulty="hard", category="ambiguous", notes="Just product name"),
    TestCase("Best paint", "brochure", difficulty="hard", category="ambiguous"),
    TestCase("Good exterior paint", "brochure", difficulty="hard", category="ambiguous"),
    TestCase("Something for my walls", "brochure", difficulty="hard", category="ambiguous"),
    TestCase("I need something washable", "pis", difficulty="hard", category="ambiguous"),
    TestCase("Recommend for exterior", "brochure", difficulty="hard", category="ambiguous"),
    TestCase("Looking for premium paint", "brochure", difficulty="hard", category="ambiguous"),
    TestCase("Calista", "brochure", expected_family="calista", difficulty="hard", category="ambiguous"),
    TestCase("One", "brochure", expected_family="one", difficulty="hard", category="ambiguous"),
    TestCase("Help me choose", "brochure", difficulty="hard", category="ambiguous"),
    TestCase("Options", "brochure", difficulty="hard", category="ambiguous"),
    TestCase("What do you have?", "brochure", difficulty="hard", category="ambiguous"),
    TestCase("Need paint", "brochure", difficulty="hard", category="ambiguous"),
    TestCase("Paint for home", "brochure", difficulty="hard", category="ambiguous"),
    TestCase("Style Color Smart", "pis", "style color smart", "style", difficulty="hard", category="ambiguous"),
    TestCase("Allwood Melamine", "pis", "allwood melamine", "allwood", difficulty="hard", category="ambiguous"),

    # ====================================================================
    # EDGE CASES - Typos, special chars, etc. (15 cases)
    # ====================================================================
    TestCase("Waranty for Calista", "warranty", expected_family="calista", difficulty="edge_case", category="typo"),
    TestCase("Prise of One True Life", "pricing", "one true life", "one", difficulty="edge_case", category="typo"),
    TestCase("Comparision between One and Calista", "comparison", expected_families=["one", "calista"], difficulty="edge_case", category="typo"),
    TestCase("Garentee period", "warranty", difficulty="edge_case", category="typo"),
    TestCase("CALISTA EVER CLEAR PRICE", "pricing", "calista ever clear", "calista", difficulty="edge_case", category="case"),
    TestCase("WHAT IS THE WARRANTY?", "warranty", difficulty="edge_case", category="case"),
    TestCase("Price???", "pricing", difficulty="edge_case", category="special_char"),
    TestCase("WARRANTY!!!", "warranty", difficulty="edge_case", category="special_char"),
    TestCase("Features...", "pis", difficulty="edge_case", category="special_char"),
    TestCase("Price and warranty of Calista", "pricing", expected_family="calista", difficulty="edge_case", category="multi_intent", notes="First intent wins"),
    TestCase("Features and cost of Style", "pis", expected_family="style", difficulty="edge_case", category="multi_intent"),
    TestCase("Is Calista better?", "comparison", expected_family="calista", difficulty="edge_case", notes="Better than what?"),
    TestCase("Which one?", "brochure", difficulty="edge_case", category="vague"),
    TestCase("Difference", "comparison", difficulty="edge_case", category="vague"),
    TestCase("Best", "brochure", difficulty="edge_case", category="vague"),

    # ====================================================================
    # OUT OF SCOPE (10 cases) - Should not hallucinate
    # ====================================================================
    TestCase("Best restaurant near me", "general", difficulty="edge_case", category="out_of_scope"),
    TestCase("How's the weather?", "general", difficulty="edge_case", category="out_of_scope"),
    TestCase("Who is the CEO?", "general", difficulty="edge_case", category="out_of_scope"),
    TestCase("Book a painter", "general", difficulty="edge_case", category="out_of_scope"),
    TestCase("Hello", "general", difficulty="edge_case", category="out_of_scope"),
    TestCase("Thank you", "general", difficulty="edge_case", category="out_of_scope"),
    TestCase("What time is it?", "general", difficulty="edge_case", category="out_of_scope"),
    TestCase("Play music", "general", difficulty="edge_case", category="out_of_scope"),
    TestCase("Random gibberish asdfgh", "general", difficulty="edge_case", category="out_of_scope"),
    TestCase("Can you help me?", "general", difficulty="edge_case", category="out_of_scope"),
]


def run_evaluation():
    """Run classification evaluation and generate report."""
    print("Initializing classifier...")
    classifier = get_hybrid_classifier()

    results = {
        "total": 0,
        "correct": 0,
        "by_intent": defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0}),
        "by_difficulty": defaultdict(lambda: {"total": 0, "correct": 0}),
        "by_category": defaultdict(lambda: {"total": 0, "correct": 0}),
        "by_source": defaultdict(int),
        "failures": [],
        "latencies": [],
    }

    print("=" * 70)
    print("ACME PAINTS RAG - CLASSIFICATION EVALUATION")
    print("=" * 70)
    print(f"Total test cases: {len(GOLDEN_DATASET)}")
    print()
    print("Running tests...")
    print()

    for i, tc in enumerate(GOLDEN_DATASET, 1):
        if not tc.query:  # Skip empty queries
            continue

        results["total"] += 1

        # Time the classification
        start = time.perf_counter()
        try:
            result = classifier.classify(tc.query)
            latency_ms = (time.perf_counter() - start) * 1000
            results["latencies"].append(latency_ms)

            # Check correctness
            predicted = result.intent.value
            expected = tc.expected_intent

            # Special handling for out-of-scope detection:
            # If expected is "general" and source is "out_of_scope", that's correct
            # Even if intent is different (since OOS detection returns low confidence)
            if expected == "general" and result.source == "out_of_scope":
                is_correct = True
            elif expected == "general" and result.confidence <= 0.20:
                # Very low confidence also indicates OOS
                is_correct = True
            else:
                is_correct = predicted == expected

            # Update metrics
            if is_correct:
                results["correct"] += 1
                results["by_intent"][expected]["tp"] += 1
            else:
                results["by_intent"][expected]["fn"] += 1
                results["by_intent"][predicted]["fp"] += 1
                results["failures"].append({
                    "query": tc.query,
                    "expected": expected,
                    "predicted": predicted,
                    "confidence": result.confidence,
                    "source": result.source,
                    "difficulty": tc.difficulty,
                    "category": tc.category,
                    "notes": tc.notes,
                })

            results["by_difficulty"][tc.difficulty]["total"] += 1
            results["by_difficulty"][tc.difficulty]["correct"] += int(is_correct)

            results["by_category"][tc.category]["total"] += 1
            results["by_category"][tc.category]["correct"] += int(is_correct)

            results["by_source"][result.source] += 1

            # Progress indicator
            status = "✓" if is_correct else "✗"
            if i % 20 == 0 or not is_correct:
                if not is_correct:
                    print(f"  {status} [{i:3d}] \"{tc.query[:40]}...\" Expected: {expected}, Got: {predicted}")

        except Exception as e:
            print(f"  ERROR [{i:3d}] \"{tc.query[:40]}...\" - {e}")
            results["failures"].append({
                "query": tc.query,
                "expected": tc.expected_intent,
                "predicted": "ERROR",
                "confidence": 0,
                "source": "error",
                "difficulty": tc.difficulty,
                "category": tc.category,
                "notes": str(e),
            })

    # Calculate metrics
    accuracy = results["correct"] / results["total"] * 100 if results["total"] > 0 else 0
    avg_latency = sum(results["latencies"]) / len(results["latencies"]) if results["latencies"] else 0

    # Print summary
    print()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Overall Accuracy: {accuracy:.1f}% ({results['correct']}/{results['total']})")
    print(f"Average Latency: {avg_latency:.2f}ms")
    print()

    # Per-intent metrics
    print("=" * 70)
    print("PER-INTENT METRICS (Precision / Recall / F1)")
    print("=" * 70)
    print(f"{'Intent':<12} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
    print("-" * 54)

    for intent in ["pricing", "warranty", "pis", "brochure", "comparison", "general"]:
        metrics = results["by_intent"][intent]
        tp, fp, fn = metrics["tp"], metrics["fp"], metrics["fn"]
        support = tp + fn
        precision = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        print(f"{intent:<12} {precision:>9.1f}% {recall:>9.1f}% {f1:>9.1f}% {support:>10}")

    # By difficulty
    print()
    print("=" * 70)
    print("BY DIFFICULTY")
    print("=" * 70)
    for diff in ["easy", "medium", "hard", "edge_case"]:
        stats = results["by_difficulty"].get(diff, {"total": 0, "correct": 0})
        if stats["total"] > 0:
            acc = stats["correct"] / stats["total"] * 100
            print(f"{diff:<12}: {acc:>6.1f}% ({stats['correct']:>3}/{stats['total']:<3})")

    # By category
    print()
    print("=" * 70)
    print("BY CATEGORY")
    print("=" * 70)
    for cat in sorted(results["by_category"].keys()):
        stats = results["by_category"][cat]
        if stats["total"] > 0:
            acc = stats["correct"] / stats["total"] * 100
            print(f"{cat:<15}: {acc:>6.1f}% ({stats['correct']:>3}/{stats['total']:<3})")

    # By source (rule vs semantic vs fallback)
    print()
    print("=" * 70)
    print("CLASSIFICATION SOURCE DISTRIBUTION")
    print("=" * 70)
    for source, count in sorted(results["by_source"].items()):
        pct = count / results["total"] * 100
        print(f"{source:<12}: {pct:>6.1f}% ({count:>3}/{results['total']})")

    # Failures
    if results["failures"]:
        print()
        print("=" * 70)
        print(f"FAILURES ({len(results['failures'])} cases)")
        print("=" * 70)
        for i, f in enumerate(results["failures"][:25], 1):  # Show first 25
            print(f"\n{i:2d}. Query: \"{f['query']}\"")
            print(f"    Expected: {f['expected']:12} | Predicted: {f['predicted']:12} (conf={f['confidence']:.2f}, src={f['source']})")
            print(f"    Difficulty: {f['difficulty']}, Category: {f['category']}")
            if f['notes']:
                print(f"    Notes: {f['notes']}")

    # Confusion matrix summary
    print()
    print("=" * 70)
    print("CONFUSION ANALYSIS (Most Common Misclassifications)")
    print("=" * 70)
    confusion = defaultdict(int)
    for f in results["failures"]:
        if f["predicted"] != "ERROR":
            confusion[(f["expected"], f["predicted"])] += 1

    for (expected, predicted), count in sorted(confusion.items(), key=lambda x: -x[1])[:10]:
        print(f"  {expected:12} -> {predicted:12}: {count} cases")

    # Save detailed results
    output_file = "classification_eval_results.json"
    with open(output_file, "w") as f:
        json.dump({
            "summary": {
                "accuracy": accuracy,
                "avg_latency_ms": avg_latency,
                "total_tests": results["total"],
                "correct": results["correct"],
            },
            "failures": results["failures"],
            "by_intent": {k: dict(v) for k, v in results["by_intent"].items()},
            "by_difficulty": {k: dict(v) for k, v in results["by_difficulty"].items()},
            "by_category": {k: dict(v) for k, v in results["by_category"].items()},
            "by_source": dict(results["by_source"]),
        }, f, indent=2)

    print()
    print("=" * 70)
    print(f"Detailed results saved to: {output_file}")
    print("=" * 70)

    # Final verdict
    print()
    if accuracy >= 85:
        print("✅ PASS: Classification accuracy meets target (>= 85%)")
    elif accuracy >= 75:
        print("⚠️  WARNING: Classification accuracy is acceptable but could improve (75-85%)")
    else:
        print("❌ FAIL: Classification accuracy below acceptable threshold (< 75%)")

    return results


if __name__ == "__main__":
    run_evaluation()
