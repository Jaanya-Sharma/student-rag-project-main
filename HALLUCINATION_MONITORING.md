# Hallucination Monitoring

This document describes the hallucination detection system integrated into the RAG Learning App, including detection methods, logging infrastructure, baseline metrics, and initial evaluation results.

## Overview

Hallucination occurs when an LLM generates plausible-sounding information that is not supported by the retrieved source documents. Our monitoring system runs **after every answer generation** to assess grounding quality and log metrics for ongoing analysis.

```
User Query → Retrieval → Generation → [Monitoring] → Response + Metrics
                                          │
                    ┌─────────────────────┼─────────────────────┐
                    ▼                     ▼                     ▼
            LLM-as-Judge          Similarity Scoring      Retrieval Confidence
            (cross-validation)    (embedding-based)       (ChromaDB distances)
                    │                     │                     │
                    └─────────────────────┴─────────────────────┘
                                          ▼
                              Combined Verdict + Logging
```

## Detection Methods

We implement **three automated detection methods**, with two used for hallucination classification and one for retrieval quality:

### 1. LLM-as-Judge (Cross-Validation / Fact-Checking)

Gemini evaluates whether the generated answer is supported by the retrieved source documents. It returns one of three verdicts:

| Verdict | Meaning |
|---------|---------|
| `GROUNDED` | Answer is fully supported by the documents |
| `PARTIAL` | Answer is partly supported; includes unverified information |
| `HALLUCINATED` | Answer is not supported by the documents |

This method catches semantic mismatches that keyword or embedding checks might miss (e.g., the model stating a fact that sounds related but isn't in the sources).

### 2. Similarity Scoring (Embedding-Based)

The answer and each source document are embedded using `all-MiniLM-L6-v2`. We compute **cosine similarity** between the answer embedding and each source embedding:

- **max_similarity** — highest similarity to any single source (primary signal)
- **avg_similarity** — average across all retrieved sources

Thresholds (configured in `config.py`):

| Setting | Default | Purpose |
|---------|---------|---------|
| `ANSWER_SIMILARITY_THRESHOLD` | 0.45 | Below this → likely not grounded |
| `SIMILARITY_WARNING_THRESHOLD` | 0.35 | Below this → escalate to HALLUCINATED |

This method is fast, deterministic, and does not require an additional API call.

### 3. Retrieval Confidence (Baseline Signal)

ChromaDB L2 distances from retrieval are converted to a 0–1 confidence score:

```
confidence = max(0, 1 - avg_distance / 2)
```

Low retrieval confidence often correlates with hallucination risk, especially for off-topic queries.

### Combined Verdict Logic

Both LLM-as-judge and similarity scoring contribute to the final verdict via cross-validation in `_combine_verdicts()`:

1. **GROUNDED** — LLM says grounded AND max similarity ≥ 0.45
2. **HALLUCINATED** — LLM says hallucinated OR max similarity < 0.35
3. **PARTIAL** — Mixed signals or similarity between thresholds

This reduces false negatives where one method alone might miss a problem.

## Logging Infrastructure

Every query processed through `run_rag()` logs a structured event via `log_monitoring_event()`.

### Log Files

| File | Format | Purpose |
|------|--------|---------|
| `logs/monitoring.jsonl` | JSON Lines | Machine-readable event stream for analysis |
| `logs/monitoring.log` | Text | Human-readable summary log |
| `logs/baseline_metrics.json` | JSON | Aggregated baseline report |

### Event Schema (monitoring.jsonl)

```json
{
  "timestamp": "2026-08-08T18:00:43.982749+00:00",
  "query": "What is Python and what is it used for?",
  "answer_length": 286,
  "num_sources": 3,
  "retrieval_confidence": 0.6,
  "distances": [0.404, 0.839, 1.182],
  "grounding_verdict": "GROUNDED",
  "llm_verdict": "GROUNDED",
  "is_grounded": true,
  "max_answer_similarity": 0.996,
  "avg_answer_similarity": 0.655,
  "detection_methods": ["llm_as_judge", "similarity_scoring"]
}
```

### Baseline Metrics

The `MonitoringMetrics` class aggregates events into baseline statistics:

- **grounded_rate** — fraction of queries classified as GROUNDED
- **hallucination_rate** — fraction classified as HALLUCINATED
- **avg_retrieval_confidence** — mean retrieval confidence across queries
- **avg_max_similarity** — mean answer-to-source similarity
- **verdict_distribution** — breakdown by verdict type

Run baseline evaluation:

```bash
python run_baseline_evaluation.py
```

> **Note:** The script includes 15-second delays between queries to respect Gemini free-tier rate limits (5 requests/minute). Each query uses 2 API calls (generation + judge).

## UI Integration

The Streamlit app displays three metrics for each assistant response:

- **Confidence** — retrieval quality (green > 60%, orange > 30%, red otherwise)
- **Grounding** — combined hallucination verdict
- **Answer similarity** — max cosine similarity to sources (green ≥ 0.45)

Warnings appear when the verdict is PARTIAL or HALLUCINATED.

## Initial Baseline Results

Evaluation run on **2026-08-08** using on-topic queries from the knowledge base.

### Sample Query Results

| Query | Verdict | Confidence | Max Similarity |
|-------|---------|------------|----------------|
| What is Python and what is it used for? | GROUNDED | 60% | 0.996 |
| Explain supervised machine learning. | GROUNDED | 58% | 0.957 |

### Aggregated Metrics (partial run, 3 events)

| Metric | Value |
|--------|-------|
| Total queries logged | 3 |
| Grounded rate | 100% |
| Hallucination rate | 0% |
| Avg retrieval confidence | 0.593 |
| Avg max answer similarity | 0.983 |

### Observations

1. **On-topic queries perform well** — Both tested tech questions received GROUNDED verdicts with very high similarity scores (> 0.95), indicating the model stayed close to retrieved content.

2. **LLM-as-judge and similarity scoring agree** — For on-topic queries, both methods consistently returned GROUNDED, validating the cross-validation approach.

3. **Retrieval confidence is moderate** — Confidence scores of 58–60% reflect that not all retrieved documents are equally relevant (distance spread of 0.4–1.2), even when the top match is strong.

4. **Off-topic queries expected to differ** — Queries like "Who won the Super Bowl?" should show lower confidence and potentially HALLUCINATED/PARTIAL verdicts once Week 14 filtering is implemented. Run the full baseline script to capture these cases.

### Expected Baseline Targets

After a full 10-query baseline run:

| Query Category | Expected Verdict | Expected Max Similarity |
|----------------|------------------|-------------------------|
| On-topic (5 queries) | GROUNDED | > 0.80 |
| Partially related (2 queries) | PARTIAL or GROUNDED | 0.45–0.80 |
| Off-topic (3 queries) | PARTIAL or HALLUCINATED | < 0.45 |

## Configuration

Key settings in `config.py`:

```python
MONITORING_LOG_DIR = "logs"
ANSWER_SIMILARITY_THRESHOLD = 0.45
SIMILARITY_WARNING_THRESHOLD = 0.35
```

## Files Modified

| File | Changes |
|------|---------|
| `monitoring.py` | Similarity scoring, combined verdicts, logging, `MonitoringMetrics` |
| `rag_pipeline.py` | Calls `log_monitoring_event()` after each response |
| `app.py` | Displays answer similarity metric in UI |
| `config.py` | Monitoring thresholds and log directory |
| `run_baseline_evaluation.py` | Script to establish baseline metrics |

## Next Steps

- **Week 14 filtering** will reduce hallucination risk upstream by rejecting irrelevant retrievals before generation
- Tune `ANSWER_SIMILARITY_THRESHOLD` based on full baseline results
- Add alerting when hallucination_rate exceeds a threshold over a rolling window
- Consider caching LLM-as-judge results for identical answer/source pairs to reduce API usage
