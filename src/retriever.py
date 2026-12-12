from functools import lru_cache

from src.embeddings import embed_query
from src.vector_store import get_store

TOP_K = 3
SIMILARITY_THRESHOLD = 0.25


@lru_cache(maxsize=1)
def _load_store():
    """Load the index and documents once, then reuse them."""
    return get_store()


def retrieve(question: str, top_k: int = TOP_K, threshold: float = SIMILARITY_THRESHOLD) -> list[dict]:
    """Return up to top_k records scoring at or above the threshold, best first."""
    question = question.strip()
    if not question:
        return []

    index, docs = _load_store()
    scores, ids = index.search(embed_query(question), min(top_k, index.ntotal))

    results = []
    for score, i in zip(scores[0], ids[0]):
        if i == -1:
            continue
        if score >= threshold:
            results.append({**docs[i], "score": float(score)})
    return results


if __name__ == "__main__":
    test_questions = [
        "What courses are available?",
        "Which academic programs can I study?",
        "Does the institution help students find jobs?",
        "What is the hostel fee?",
        "Does the college offer scholarships?",
        "What is the weather today?",
        "Who won the cricket world cup?",
    ]
    for q in test_questions:
        hits = retrieve(q)
        print(f"\nQ: {q}  ->  {len(hits)} record(s) above threshold")
        for h in hits:
            print(f"   {h['score']:.3f}  (row {h['source_row']})  {h['question']}")