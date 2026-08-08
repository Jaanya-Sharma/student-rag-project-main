# monitoring.py
# -------------
# This file monitors the quality of our RAG app's responses.
#
# What is hallucination?
# Even when we give an LLM context documents, it sometimes generates
# information that isn't actually in those documents. It "fills in the gaps"
# with plausible-sounding but unverified facts. This is called hallucination.
#
# Detection methods implemented:
#   1. LLM-as-judge (cross-validation): Gemini evaluates whether the answer
#      is supported by the retrieved source documents.
#   2. Similarity scoring: Embed the answer and compare it to source documents
#      using cosine similarity — low scores indicate potential hallucination.
#   3. Retrieval confidence: Convert ChromaDB distances into a 0–1 score.
#
# All checks are logged to logs/monitoring.jsonl for baseline tracking.

import json
import logging
import math
import os
import time
from datetime import datetime, timezone

from google import genai
from google.genai import types

from config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    MONITORING_LOG_DIR,
    ANSWER_SIMILARITY_THRESHOLD,
    SIMILARITY_WARNING_THRESHOLD,
)
from embeddings import embed_text, embed_documents

_client = genai.Client(api_key=GEMINI_API_KEY)

# --- Logging setup ---
os.makedirs(MONITORING_LOG_DIR, exist_ok=True)

_logger = logging.getLogger("rag.monitoring")
if not _logger.handlers:
    _logger.setLevel(logging.INFO)
    _file_handler = logging.FileHandler(
        os.path.join(MONITORING_LOG_DIR, "monitoring.log"),
        encoding="utf-8",
    )
    _file_handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    )
    _logger.addHandler(_file_handler)


def _cosine_similarity(vec_a, vec_b):
    """Compute cosine similarity between two embedding vectors."""
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def calculate_answer_similarity(answer, context_docs):
    """
    Measure how semantically similar the generated answer is to the source documents.

    High similarity suggests the answer stays close to retrieved content.
    Low similarity may indicate the model added information not present in sources.

    Returns:
        dict with max_similarity, avg_similarity, and per-document scores.
    """
    if not answer or not context_docs:
        return {
            "max_similarity": 0.0,
            "avg_similarity": 0.0,
            "per_doc_similarity": [],
        }

    answer_embedding = embed_text(answer)
    doc_embeddings = embed_documents(context_docs)

    per_doc = [
        round(_cosine_similarity(answer_embedding, doc_emb), 3)
        for doc_emb in doc_embeddings
    ]

    return {
        "max_similarity": round(max(per_doc), 3),
        "avg_similarity": round(sum(per_doc) / len(per_doc), 3),
        "per_doc_similarity": per_doc,
    }


def _llm_judge_verdict(answer, context_docs, max_retries=3):
    """Ask Gemini to classify grounding: GROUNDED, PARTIAL, or HALLUCINATED."""
    context = "\n\n".join(
        [f"Document {i+1}: {doc}" for i, doc in enumerate(context_docs)]
    )

    prompt = f"""You are evaluating an AI-generated answer for hallucinations.

Compare the answer against the provided source documents.

Source Documents:
{context}

Generated Answer:
{answer}

Classify the answer using exactly one word:

GROUNDED:
The answer is fully supported by the documents.

PARTIAL:
The answer is partly supported but includes some information not clearly found in the documents.

HALLUCINATED:
The answer is not supported by the documents.

Return only:
GROUNDED, PARTIAL, or HALLUCINATED
"""

    for attempt in range(max_retries):
        try:
            response = _client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.0),
            )
            verdict = response.text.strip().upper()
            if verdict not in ("GROUNDED", "PARTIAL", "HALLUCINATED"):
                verdict = "PARTIAL"
            return verdict
        except Exception as e:
            if "429" in str(e) and attempt < max_retries - 1:
                wait = 30 * (attempt + 1)
                _logger.warning("Rate limited on LLM judge, retrying in %ds", wait)
                time.sleep(wait)
            else:
                raise


def _combine_verdicts(llm_verdict, similarity_scores):
    """
    Cross-validate LLM-as-judge with similarity scoring.

    When both methods agree, confidence is high. When they disagree,
    we escalate warnings to catch cases one method might miss.
    """
    max_sim = similarity_scores["max_similarity"]
    avg_sim = similarity_scores["avg_similarity"]
    similarity_pass = max_sim >= ANSWER_SIMILARITY_THRESHOLD

    if llm_verdict == "GROUNDED" and similarity_pass:
        return "GROUNDED", "", True

    if llm_verdict == "HALLUCINATED" or max_sim < SIMILARITY_WARNING_THRESHOLD:
        warning = (
            "Warning: This answer may contain information not found in the source documents."
        )
        return "HALLUCINATED", warning, False

    if llm_verdict == "PARTIAL" or not similarity_pass:
        warning = (
            "Note: This answer may include some information beyond the provided sources."
        )
        return "PARTIAL", warning, False

    warning = "Note: Similarity scoring flagged this answer for review."
    return "PARTIAL", warning, False


def check_hallucination(answer, context_docs):
    """
    Run automated hallucination detection using LLM-as-judge and similarity scoring.

    Returns a grounding dict with verdict, similarity metrics, and detection method details.
    """
    try:
        similarity = calculate_answer_similarity(answer, context_docs)
        llm_verdict = _llm_judge_verdict(answer, context_docs)
        verdict, warning, is_grounded = _combine_verdicts(llm_verdict, similarity)

        result = {
            "verdict": verdict,
            "is_grounded": is_grounded,
            "warning": warning,
            "llm_verdict": llm_verdict,
            "similarity": similarity,
            "detection_methods": ["llm_as_judge", "similarity_scoring"],
        }
        return result

    except Exception as e:
        _logger.error("Hallucination check failed: %s", e)
        return {
            "verdict": "UNKNOWN",
            "is_grounded": True,
            "warning": "",
            "llm_verdict": "UNKNOWN",
            "similarity": {"max_similarity": 0.0, "avg_similarity": 0.0, "per_doc_similarity": []},
            "detection_methods": [],
        }


def calculate_confidence(distances):
    """
    Convert ChromaDB similarity distances into a 0–1 retrieval confidence score.
    """
    if not distances:
        return 0.0

    avg_distance = sum(distances) / len(distances)
    confidence = max(0.0, 1.0 - (avg_distance / 2.0))
    return round(confidence, 2)


def log_monitoring_event(query, answer, sources, distances, confidence, grounding):
    """
    Write a structured JSON event to logs/monitoring.jsonl and the text log.
    """
    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "query": query,
        "answer_length": len(answer),
        "num_sources": len(sources),
        "retrieval_confidence": confidence,
        "distances": [round(d, 3) for d in distances],
        "grounding_verdict": grounding.get("verdict", "UNKNOWN"),
        "llm_verdict": grounding.get("llm_verdict", "UNKNOWN"),
        "is_grounded": grounding.get("is_grounded", True),
        "max_answer_similarity": grounding.get("similarity", {}).get("max_similarity", 0.0),
        "avg_answer_similarity": grounding.get("similarity", {}).get("avg_similarity", 0.0),
        "detection_methods": grounding.get("detection_methods", []),
    }

    jsonl_path = os.path.join(MONITORING_LOG_DIR, "monitoring.jsonl")
    with open(jsonl_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")

    _logger.info(
        "query=%r verdict=%s confidence=%.2f max_sim=%.3f",
        query[:80],
        event["grounding_verdict"],
        confidence,
        event["max_answer_similarity"],
    )

    return event


class MonitoringMetrics:
    """Aggregate baseline metrics from monitoring log events."""

    def __init__(self, log_path=None):
        self.log_path = log_path or os.path.join(MONITORING_LOG_DIR, "monitoring.jsonl")

    def load_events(self):
        if not os.path.exists(self.log_path):
            return []

        events = []
        with open(self.log_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    events.append(json.loads(line))
        return events

    def compute_baseline(self):
        """
        Compute baseline metrics from all logged monitoring events.

        Returns summary statistics for verdict distribution, confidence, and similarity.
        """
        events = self.load_events()
        if not events:
            return {
                "total_queries": 0,
                "verdict_distribution": {},
                "avg_retrieval_confidence": 0.0,
                "avg_max_similarity": 0.0,
                "grounded_rate": 0.0,
                "hallucination_rate": 0.0,
            }

        total = len(events)
        verdicts = {}
        confidences = []
        max_sims = []

        for event in events:
            verdict = event.get("grounding_verdict", "UNKNOWN")
            verdicts[verdict] = verdicts.get(verdict, 0) + 1
            confidences.append(event.get("retrieval_confidence", 0.0))
            max_sims.append(event.get("max_answer_similarity", 0.0))

        grounded_count = verdicts.get("GROUNDED", 0)
        hallucinated_count = verdicts.get("HALLUCINATED", 0)

        return {
            "total_queries": total,
            "verdict_distribution": {
                k: round(v / total, 3) for k, v in verdicts.items()
            },
            "verdict_counts": verdicts,
            "avg_retrieval_confidence": round(sum(confidences) / total, 3),
            "avg_max_similarity": round(sum(max_sims) / total, 3),
            "grounded_rate": round(grounded_count / total, 3),
            "hallucination_rate": round(hallucinated_count / total, 3),
        }

    def save_baseline_report(self, output_path=None):
        """Save baseline metrics to a JSON report file."""
        baseline = self.compute_baseline()
        output_path = output_path or os.path.join(
            MONITORING_LOG_DIR, "baseline_metrics.json"
        )
        baseline["generated_at"] = datetime.now(timezone.utc).isoformat()

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(baseline, f, indent=2)

        return baseline
