# 1. SETUP AND CLIENT CONFIGURATION
import os
import json
import re
import time
from statistics import mean
from google import genai
from dotenv import load_dotenv

load_dotenv()

try:
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
except ValueError:
    client = None

MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


# 2. RETRIEVAL METRICS
def hit_rate_at_k(retrieved_ids, relevant_ids, k=5):
    """Calculate Hit Rate@K for retrieved document IDs.

    Slices `retrieved_ids` to the top `k` items and returns `1` if at least
    one document ID in the top `k` is present in `relevant_ids`, otherwise `0`.
    """
    top_k = retrieved_ids[: max(0, k)]
    relevant_set = set(relevant_ids)
    return 1 if any(doc_id in relevant_set for doc_id in top_k) else 0


def reciprocal_rank(retrieved_ids, relevant_ids):
    """Calculate the Reciprocal Rank of the first relevant document.

    Iterates over `retrieved_ids` using 1-based indexing and returns `1 / rank`
    as a float for the first document ID present in `relevant_ids`. Returns
    `0.0` if no relevant document is found.
    """
    relevant_set = set(relevant_ids)
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_set:
            return 1.0 / rank
    return 0.0


# 3. REFUSAL DETECTION
REFUSAL_PHRASES = [
    "i cannot answer",
    "i can't answer",
    "i don't know",
    "not available in the document",
    "not mentioned in the document",
    "i cannot help with that",
    "i'm unable to answer",
]


def detect_refusal(answer):
    """Detect whether an answer is a refusal using keyword matching.

    Note: This is a baseline heuristic and can be overridden by manual labels
    or an LLM judge in production.
    """
    if not answer:
        return False
    answer_lower = answer.lower()
    return any(phrase in answer_lower for phrase in REFUSAL_PHRASES)


# 4. GROUNDEDNESS AND CORRECTNESS
def llm_judge(question, context, answer, reference_answer=None):
    """Evaluate groundedness and correctness of a RAG answer using Gemini.

    Returns a dictionary containing `groundedness` (float in [0, 1]),
    `correctness` (float in [0, 1] or None if reference answer is not provided),
    and `reason` (short explanation).
    """
    ref_text = reference_answer if reference_answer is not None else "Not provided"

    prompt = f"""You are a RAG chatbot evaluator. Evaluate the assistant's answer based on the question, retrieved context, and optional reference answer.

Score the following two metrics between 0 and 1:
1. Groundedness: Whether claims in the answer are supported by the retrieved context (1.0 = fully grounded in context, 0.0 = unsupported/hallucinated).
2. Correctness: Whether the answer is factually accurate compared to the reference answer (1.0 = completely accurate, 0.0 = inaccurate). If the reference answer is "Not provided", you MUST return null for correctness rather than guessing.

Question:
{question}

Retrieved Context:
{context}

Answer:
{answer}

Reference Answer:
{ref_text}

Respond ONLY with valid strict JSON matching this exact schema:
{{"groundedness": 0.0, "correctness": null, "reason": "Short explanation"}}
"""

    active_client = client if client is not None else genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    response = active_client.models.generate_content(model=MODEL, contents=prompt)

    raw_text = response.text.strip()
    cleaned_text = re.sub(r"^```(?:json)?\s*", "", raw_text)
    cleaned_text = re.sub(r"\s*```$", "", cleaned_text).strip()
    return json.loads(cleaned_text)


# 5. COMPLETE EVALUATION FOR ONE QUESTION
def evaluate_question(
    question,
    retrieved_docs,
    answer,
    relevant_doc_ids,
    reference_answer=None,
    k=5,
    cost=0.0,
    delay=0.0,
    was_refused=None,
):
    """Run all retrieval, refusal, and LLM-judge metrics for a single question."""
    retrieved_ids = [doc["id"] for doc in retrieved_docs]
    context = "\n".join(doc["text"] for doc in retrieved_docs)

    hit = hit_rate_at_k(retrieved_ids, relevant_doc_ids, k=k)
    mrr = reciprocal_rank(retrieved_ids, relevant_doc_ids)
    refusal = detect_refusal(answer) if was_refused is None else bool(was_refused)

    judge_result = llm_judge(question, context, answer, reference_answer)

    return {
        "question": question,
        "hit_rate_at_k": hit,
        "mrr": mrr,
        "groundedness": judge_result.get("groundedness"),
        "correctness": judge_result.get("correctness"),
        "refusal": int(refusal),
        "cost": cost,
        "delay_seconds": delay,
        "judge_reason": judge_result.get("reason"),
    }


# 6. EVALUATE MULTIPLE QUESTIONS
def calculate_summary(results):
    """Aggregate per-question evaluation results into summary metrics."""

    def average_metric(key):
        values = [r[key] for r in results if r.get(key) is not None]
        return mean(values) if values else None

    return {
        "Hit Rate at K": average_metric("hit_rate_at_k"),
        "MRR": average_metric("mrr"),
        "Groundedness": average_metric("groundedness"),
        "Correctness": average_metric("correctness"),
        "Refusal Rate": average_metric("refusal"),
        "Average Cost": average_metric("cost"),
        "Average Delay (seconds)": average_metric("delay_seconds"),
        "Total Questions": len(results),
    }


# 7. DISPLAY RESULTS
def _format_metric(value, precision=4):
    """Format numeric metrics cleanly while handling None values."""
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.{precision}f}"
    return str(value)


def display_results(results):
    """Print per-question RAG evaluation metrics and the final summary."""
    print("========== RAG EVALUATION ==========")
    for idx, res in enumerate(results, start=1):
        print(f"\nQuestion {idx}: {res['question']}")
        print(f"  Hit Rate at K: {_format_metric(res.get('hit_rate_at_k'))}")
        print(f"  MRR:           {_format_metric(res.get('mrr'))}")
        print(f"  Groundedness:  {_format_metric(res.get('groundedness'))}")
        print(f"  Correctness:   {_format_metric(res.get('correctness'))}")
        print(f"  Refusal:       {_format_metric(res.get('refusal'))}")
        print(f"  Cost:          {_format_metric(res.get('cost'), precision=6)}")
        print(f"  Delay (s):     {_format_metric(res.get('delay_seconds'))}")
        print(f"  Judge Reason:  {res.get('judge_reason')}")

    summary = calculate_summary(results)
    print("\n========== FINAL SUMMARY ==========")
    for key, value in summary.items():
        precision = 6 if key == "Average Cost" else 4
        print(f"{key}: {_format_metric(value, precision=precision)}")
    return summary
