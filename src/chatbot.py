from src.llm import FALLBACK_MESSAGE, filter_relevant_records, generate_answer
from src.retriever import retrieve


def answer_question(question: str) -> dict:
    """Run the full RAG pipeline for one question.

    Returns a dict with:
      answer    - the final text shown to the user
      found     - True if the answer is grounded in dataset records
      sources   - the records the answer is based on (empty if not found)
      retrieved - all records retrieved before filtering (for debugging/scores)
      reason    - why the fallback was used, if it was
    """
    question = question.strip()
    if not question:
        return {"answer": "Please type a question.", "found": False,
                "sources": [], "retrieved": [], "reason": "empty_question"}

    # 1. Semantic search with a similarity threshold
    retrieved = retrieve(question)
    if not retrieved:
        return {"answer": FALLBACK_MESSAGE, "found": False,
                "sources": [], "retrieved": [], "reason": "below_threshold"}

    # 2. Keep only records that directly state what was asked
    relevant = filter_relevant_records(question, retrieved)
    if not relevant:
        return {"answer": FALLBACK_MESSAGE, "found": False,
                "sources": [], "retrieved": retrieved, "reason": "not_answerable"}

    # 3. Generate the answer from the relevant records only
    answer = generate_answer(question, relevant)
    found = answer.strip() != FALLBACK_MESSAGE
    return {"answer": answer, "found": found,
            "sources": relevant if found else [], "retrieved": retrieved,
            "reason": "" if found else "llm_declined"}


if __name__ == "__main__":
    for q in [
        "Which academic programs can students study?",
        "What is the weather today?",
        "What is the hostel fee?",
        "What are the library timings?",
    ]:
        result = answer_question(q)
        print(f"\nQ: {q}")
        print(f"A: {result['answer']}")
        print(f"   found={result['found']}  reason={result['reason'] or '-'}")
        for s in result["sources"]:
            print(f"   source: row {s['source_row']} (score {s['score']:.2f}) {s['question']}")