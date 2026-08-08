#!/usr/bin/env python3
"""
Run baseline hallucination monitoring evaluation.

Executes a fixed set of test queries through the RAG pipeline, logs all
monitoring events, and prints baseline metrics. Use this to establish
initial performance benchmarks for grounding and similarity scores.

Usage:
    python run_baseline_evaluation.py
"""

import time

from rag_pipeline import initialize_vector_store, run_rag
from monitoring import MonitoringMetrics

# Delay between queries to respect Gemini free-tier rate limits (5 req/min).
QUERY_DELAY_SECONDS = 15

BASELINE_QUERIES = [
    # On-topic — should be well grounded
    "What is Python and what is it used for?",
    "Explain supervised machine learning.",
    "What is a transformer in NLP?",
    "How does RAG reduce hallucinations?",
    "What is ChromaDB used for?",
    # Partially related — may trigger PARTIAL verdicts
    "Compare Python and Java for beginners.",
    "What are the main steps in training a neural network?",
    # Off-topic — likely low confidence / potential hallucination
    "Who won the Super Bowl this year?",
    "What is the best pizza topping?",
    "Tell me about quantum physics experiments.",
]


def main():
    print("Initializing vector store...")
    doc_count = initialize_vector_store()
    print(f"Loaded {doc_count} documents.\n")

    print("Running baseline queries...")
    for i, query in enumerate(BASELINE_QUERIES, 1):
        if i > 1:
            time.sleep(QUERY_DELAY_SECONDS)
        print(f"  [{i}/{len(BASELINE_QUERIES)}] {query}")
        result = run_rag(query)
        verdict = result["grounding"].get("verdict", "UNKNOWN")
        confidence = result["confidence"]
        max_sim = result["grounding"].get("similarity", {}).get("max_similarity", 0.0)
        print(f"         -> verdict={verdict}, confidence={confidence:.0%}, max_sim={max_sim:.3f}")

    print("\nComputing baseline metrics...")
    metrics = MonitoringMetrics()
    baseline = metrics.save_baseline_report()

    print("\n" + "=" * 50)
    print("BASELINE METRICS")
    print("=" * 50)
    print(f"Total queries:              {baseline['total_queries']}")
    print(f"Grounded rate:              {baseline['grounded_rate']:.1%}")
    print(f"Hallucination rate:         {baseline['hallucination_rate']:.1%}")
    print(f"Avg retrieval confidence:   {baseline['avg_retrieval_confidence']:.3f}")
    print(f"Avg max answer similarity:  {baseline['avg_max_similarity']:.3f}")
    print("\nVerdict distribution:")
    for verdict, pct in baseline["verdict_distribution"].items():
        count = baseline["verdict_counts"][verdict]
        print(f"  {verdict:15s} {count:3d} ({pct:.1%})")

    print(f"\nReport saved to: logs/baseline_metrics.json")
    print(f"Event log saved to: logs/monitoring.jsonl")


if __name__ == "__main__":
    main()
