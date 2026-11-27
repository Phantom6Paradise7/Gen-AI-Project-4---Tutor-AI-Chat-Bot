# 1. SETUP AND TEXT UTILITIES
import math
import re
import time
from collections import Counter
from statistics import mean

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for",
    "from", "how", "in", "is", "it", "of", "on", "or", "that", "the", "this",
    "to", "was", "were", "what", "when", "where", "which", "who", "why", "with",
}

REFUSAL_ANSWER = "I cannot answer based on the available documents."


def _tokenize(text):
    """Extract lowercase alphanumeric tokens from text."""
    return re.findall(r"\b[a-z0-9]+\b", text.lower())


def _content_tokens(text):
    """Extract lowercase alphanumeric tokens excluding common stopwords."""
    return [tok for tok in _tokenize(text) if tok not in STOPWORDS]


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


# 3. OFFLINE LOCAL RAG SYSTEM
def retrieve_top_k(question, knowledge_base, k=5):
    """Retrieve the top-k documents from `knowledge_base` using TF-IDF cosine similarity."""
    if k <= 0 or not knowledge_base:
        return []

    query_tokens = _content_tokens(question) or _tokenize(question)
    if not query_tokens:
        return list(knowledge_base[:k])

    doc_tokens_list = [
        _content_tokens(doc["text"]) or _tokenize(doc["text"])
        for doc in knowledge_base
    ]

    num_docs = len(knowledge_base)
    doc_freq = Counter()
    for tokens in doc_tokens_list:
        doc_freq.update(set(tokens))

    def idf(term):
        return math.log((num_docs + 1) / (doc_freq.get(term, 0) + 1)) + 1.0

    def tfidf_vector(tokens):
        counts = Counter(tokens)
        total = len(tokens)
        if total == 0:
            return {}
        return {term: (count / total) * idf(term) for term, count in counts.items()}

    def cosine_similarity(vec_a, vec_b):
        if not vec_a or not vec_b:
            return 0.0
        dot = sum(weight * vec_b.get(term, 0.0) for term, weight in vec_a.items())
        norm_a = math.sqrt(sum(weight * weight for weight in vec_a.values()))
        norm_b = math.sqrt(sum(weight * weight for weight in vec_b.values()))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    query_vec = tfidf_vector(query_tokens)
    scored_docs = []
    for idx, (doc, tokens) in enumerate(zip(knowledge_base, doc_tokens_list)):
        score = cosine_similarity(query_vec, tfidf_vector(tokens))
        scored_docs.append((score, -idx, doc))

    scored_docs.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in scored_docs[:k]]


def generate_offline_answer(question, retrieved_docs, min_overlap=0.15):
    """Generate an extractive answer from the top matching sentence(s) in retrieved docs."""
    query_tokens = set(_content_tokens(question))
    if not query_tokens or not retrieved_docs:
        return REFUSAL_ANSWER

    scored_sentences = []
    for doc_idx, doc in enumerate(retrieved_docs):
        sentences = [
            sent.strip()
            for sent in re.split(r"(?<=[.!?])\s+", doc["text"].strip())
            if sent.strip()
        ]
        for sent_idx, sentence in enumerate(sentences):
            sent_tokens = set(_content_tokens(sentence))
            overlap = len(query_tokens & sent_tokens) / len(query_tokens)
            scored_sentences.append((overlap, -doc_idx, -sent_idx, sentence))

    if not scored_sentences:
        return REFUSAL_ANSWER

    scored_sentences.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    best_overlap = scored_sentences[0][0]
    if best_overlap < min_overlap:
        return REFUSAL_ANSWER

    top_sentences = [
        sent
        for overlap, _, _, sent in scored_sentences
        if overlap >= min_overlap and overlap >= best_overlap * 0.8
    ][:2]
    return " ".join(top_sentences)


def local_rag_pipeline(question, knowledge_base, k=5, min_overlap=0.15):
    """Run offline TF-IDF retrieval and extractive answer generation."""
    retrieved_docs = retrieve_top_k(question, knowledge_base, k=k)
    answer = generate_offline_answer(question, retrieved_docs, min_overlap=min_overlap)
    return {"retrieved_docs": retrieved_docs, "answer": answer}


# 4. REFUSAL DETECTION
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
    or another evaluator in production.
    """
    if not answer:
        return False
    answer_lower = answer.lower()
    return any(phrase in answer_lower for phrase in REFUSAL_PHRASES)


# 5. OFFLINE GROUNDEDNESS AND CORRECTNESS
def _token_f1(prediction, reference):
    """Compute token-level F1 overlap between two strings."""
    pred_tokens = _tokenize(prediction)
    ref_tokens = _tokenize(reference)
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0

    common = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    if common == 0:
        return 0.0

    precision = common / len(pred_tokens)
    recall = common / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def offline_judge(question, context, answer, reference_answer=None):
    """Score groundedness and correctness deterministically without external APIs.

    Returns a dictionary containing `groundedness` (float in [0, 1]),
    `correctness` (float in [0, 1] or None if reference answer is not provided),
    and `reason` (short explanation).
    """
    is_refusal = detect_refusal(answer)
    if is_refusal:
        groundedness = 1.0
        grounded_note = "Refusal detected (groundedness=1.00)."
    else:
        answer_tokens = _content_tokens(answer)
        context_token_set = set(_content_tokens(context))
        if not answer_tokens:
            groundedness = 0.0
            grounded_note = "No non-stopword answer tokens."
        else:
            supported = sum(1 for tok in answer_tokens if tok in context_token_set)
            groundedness = supported / len(answer_tokens)
            grounded_note = f"{supported}/{len(answer_tokens)} non-stopword answer tokens found in context."

    if reference_answer is None:
        correctness = None
        correctness_note = "Reference answer not provided."
    else:
        correctness = _token_f1(answer, reference_answer)
        correctness_note = f"Token F1={correctness:.2f}."

    return {
        "groundedness": groundedness,
        "correctness": correctness,
        "reason": f"{grounded_note} {correctness_note}",
    }


# 6. COMPLETE EVALUATION FOR ONE QUESTION
def evaluate_question(
    question,
    knowledge_base,
    relevant_doc_ids,
    reference_answer=None,
    k=5,
    min_overlap=0.15,
    was_refused=None,
):
    """Run local RAG pipeline and evaluate retrieval, refusal, groundedness, and correctness."""
    start_time = time.perf_counter()
    rag_output = local_rag_pipeline(
        question, knowledge_base, k=k, min_overlap=min_overlap
    )
    delay = time.perf_counter() - start_time
    cost = 0.0

    retrieved_docs = rag_output["retrieved_docs"]
    answer = rag_output["answer"]
    retrieved_ids = [doc["id"] for doc in retrieved_docs]
    context = "\n".join(doc["text"] for doc in retrieved_docs)

    hit = hit_rate_at_k(retrieved_ids, relevant_doc_ids, k=k)
    mrr = reciprocal_rank(retrieved_ids, relevant_doc_ids)
    refusal = detect_refusal(answer) if was_refused is None else bool(was_refused)

    judge_result = offline_judge(question, context, answer, reference_answer)

    return {
        "question": question,
        "hit_rate_at_k": hit,
        "mrr": mrr,
        "groundedness": judge_result["groundedness"],
        "correctness": judge_result["correctness"],
        "refusal": int(refusal),
        "cost": cost,
        "delay_seconds": delay,
        "judge_reason": judge_result["reason"],
    }


# 7. EVALUATE MULTIPLE QUESTIONS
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


# 8. DISPLAY RESULTS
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
        print(f"  Cost:          {_format_metric(res.get('cost'), precision=1)}")
        print(f"  Delay (s):     {_format_metric(res.get('delay_seconds'), precision=6)}")
        print(f"  Judge Reason:  {res.get('judge_reason')}")

    summary = calculate_summary(results)
    print("\n========== FINAL SUMMARY ==========")
    for key, value in summary.items():
        if key == "Average Cost":
            precision = 1
        elif key == "Average Delay (seconds)":
            precision = 6
        else:
            precision = 4
        print(f"{key}: {_format_metric(value, precision=precision)}")
    return summary


SAMPLE_KNOWLEDGE_BASE = [
    {
        "id": "doc1",
        "text": "Mitochondria produce ATP energy through cellular respiration in eukaryotic cells.",
    },
    {
        "id": "doc2",
        "text": "Photosynthesis occurs in chloroplasts and converts sunlight, water, and carbon dioxide into glucose and oxygen.",
    },
    {
        "id": "doc3",
        "text": "Python lists are mutable sequences, whereas Python tuples are immutable sequences.",
    },
    {
        "id": "doc4",
        "text": "Binary search runs in O(log n) worst-case time complexity on a sorted array.",
    },
]

SAMPLE_QUESTIONS = [
    {
        "question": "What do mitochondria produce during cellular respiration?",
        "relevant_doc_ids": ["doc1"],
        "reference_answer": "Mitochondria produce ATP energy through cellular respiration.",
    },
    {
        "question": "What is the time complexity of binary search on a sorted array?",
        "relevant_doc_ids": ["doc4"],
        "reference_answer": "Binary search runs in O(log n) worst-case time complexity on a sorted array.",
    },
    {
        "question": "How do Python lists differ from tuples?",
        "relevant_doc_ids": ["doc3"],
        "reference_answer": None,
    },
    {
        "question": "Who won the 2026 FIFA World Cup?",
        "relevant_doc_ids": ["doc99"],
        "reference_answer": None,
    },
]


def run_sample_evaluation(k=2):
    """Run the sample offline evaluation suite and return results and summary."""
    results = [
        evaluate_question(
            question=item["question"],
            knowledge_base=SAMPLE_KNOWLEDGE_BASE,
            relevant_doc_ids=item["relevant_doc_ids"],
            reference_answer=item["reference_answer"],
            k=k,
        )
        for item in SAMPLE_QUESTIONS
    ]
    return {"summary": calculate_summary(results), "results": results}


if __name__ == "__main__":
    eval_results = run_sample_evaluation(k=2)["results"]
    display_results(eval_results)
