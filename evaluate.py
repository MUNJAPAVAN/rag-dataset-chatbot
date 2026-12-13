from datetime import date

from src.chatbot import answer_question
from src.llm import FALLBACK_MESSAGE

# (type, question, keywords the answer must contain, or None if a fallback is expected)
TESTS = [
    ("Factual", "What courses are available?", ["B.Tech", "MBA", "MCA"]),
    ("Factual", "What is the admission process for B.Tech?", ["entrance", "counselling"]),
    ("Factual", "What is the eligibility for MBA?", ["50%", "entrance"]),
    ("Factual", "Does the college provide hostel facilities?", ["hostels"]),
    ("Factual", "What are the library timings?", ["8:30"]),
    ("Paraphrased", "Which programs can students study?", ["B.Tech", "MBA"]),
    ("Paraphrased", "Does the institution help students find jobs?", ["placement"]),
    ("Paraphrased", "How long does the B.Tech degree take?", ["4 years"]),
    ("Paraphrased", "Is there internet access on campus?", ["Wi-Fi"]),
    ("Paraphrased", "How do I get in touch with the admissions office?", ["admissions@sit.example.edu"]),
    ("Out-of-dataset", "What is the weather today?", None),
    ("Out-of-dataset", "What is the hostel fee?", None),
    ("Out-of-dataset", "Does the college offer scholarships?", None),
    ("Out-of-dataset", "Who is the principal of the college?", None),
    ("Out-of-dataset", "What is the highest package offered?", None),
]


def clean(text: str) -> str:
    return text.replace("|", "/").replace("\n", " ").strip()


rows, passed = [], 0
for n, (kind, question, keywords) in enumerate(TESTS, start=1):
    result = answer_question(question)
    answer = result["answer"]
    sources = result["sources"]

    if keywords is None:
        expected = "Fallback message (information not in dataset)"
        ok = answer.strip() == FALLBACK_MESSAGE
        grounded = "Yes (refused correctly)" if ok else "No (answered without support)"
    else:
        expected = "Answer containing: " + ", ".join(keywords)
        has_keywords = all(k.lower() in answer.lower() for k in keywords)
        source_text = " ".join(s["answer"] for s in sources).lower()
        from_sources = result["found"] and all(k.lower() in source_text for k in keywords)
        ok = has_keywords and from_sources
        grounded = "Yes (from retrieved records)" if from_sources else "No / not supported"

    passed += ok
    rows.append(
        f"| {n} | {kind} | {clean(question)} | {clean(expected)} | {clean(answer)} | {grounded} | {'Pass' if ok else 'Fail'} |"
    )
    print(f"{n:>2}. {'PASS' if ok else 'FAIL'}  {question}\n      -> {answer}")

report = [
    "# Test Report: RAG Dataset Chatbot",
    "",
    f"Date: {date.today()}  ",
    "Dataset: data/college_faq.csv (Sunrise Institute of Technology FAQ, 37 clean records)  ",
    "Embeddings: all-MiniLM-L6-v2 | Vector store: FAISS | LLM: Qwen2.5-1.5B-Instruct (local, via Hugging Face transformers)  ",
    "Retrieval: top-3, similarity threshold 0.25, plus a per-record answerability check",
    "",
    f"**Result: {passed} of {len(TESTS)} tests passed.**",
    "",
    "| # | Type | Question | Expected | Actual answer | Grounded? | Status |",
    "|---|------|----------|----------|---------------|-----------|--------|",
    *rows,
    "",
]
with open("test_report.md", "w", encoding="utf-8") as f:
    f.write("\n".join(report))
print(f"\n{passed}/{len(TESTS)} passed. Report written to test_report.md")