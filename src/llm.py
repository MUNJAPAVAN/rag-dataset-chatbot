import os

from dotenv import load_dotenv

load_dotenv()

FALLBACK_MESSAGE = "I could not find this information in the provided dataset."

SYSTEM_PROMPT = f"""You are a question-answering assistant for a college FAQ dataset.

Answer using only the retrieved context. If the context does not contain the answer, say: "{FALLBACK_MESSAGE}" Do not invent facts.

Rules:
- Use only the information in the context. Do not use general knowledge.
- Do not combine facts from different records. Do not assume or guess missing details such as fees, dates, or eligibility that are not stated.
- If the context is about a related topic but does not answer the specific question, reply with exactly the sentence above and nothing else.
- Keep answers short, clear, and in plain language."""

JUDGE_PROMPT = """You check FAQ records. Reply with only YES or NO.
Say YES only if the record directly states the specific information the question asks for.
Say NO if the record is about a different topic, or only a related topic that does not state what was asked."""


def build_prompt(question: str, records: list[dict]) -> str:
    """Put only the retrieved records and the question into the user prompt."""
    context = "\n".join(f"[{i}] {r['text']}" for i, r in enumerate(records, start=1))
    return f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"


_local = {}


def _call_local(messages: list[dict], max_new_tokens: int = 200) -> str:
    """Run a small open-weight model on the CPU via Hugging Face transformers."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name = os.getenv("LOCAL_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
    if "model" not in _local:  # load once, reuse for every question
        _local["tok"] = AutoTokenizer.from_pretrained(name)
        _local["model"] = AutoModelForCausalLM.from_pretrained(name, dtype="auto")
    tok, model = _local["tok"], _local["model"]

    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt")
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tok.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)


def _call_groq(messages: list[dict]) -> str:
    from groq import Groq

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to your .env file.")

    model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    params = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_completion_tokens": 1024,
    }
    if model.startswith("openai/gpt-oss"):
        params["reasoning_effort"] = "low"

    response = Groq(api_key=api_key).chat.completions.create(**params)
    return response.choices[0].message.content or ""


def filter_relevant_records(question: str, records: list[dict]) -> list[dict]:
    """Keep only records that directly state what the question asks for.

    Small local models tend to mix up related records, so each one is checked
    on its own with a short YES/NO question. Hosted models skip this step.
    """
    if os.getenv("LLM_PROVIDER", "local").lower() != "local":
        return records

    kept = []
    for r in records:
        messages = [
            {"role": "system", "content": JUDGE_PROMPT},
            {
                "role": "user",
                "content": f"Record: {r['text']}\n\nQuestion: {question}\n\nDoes the record state what the question asks for? Reply YES or NO.",
            },
        ]
        verdict = _call_local(messages, max_new_tokens=3).strip().upper()
        if verdict.startswith("YES"):
            kept.append(r)
    return kept


def generate_answer(question: str, records: list[dict]) -> str:
    """Ask the LLM to answer from the retrieved records only."""
    if not records:
        return FALLBACK_MESSAGE

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_prompt(question, records)},
    ]
    provider = os.getenv("LLM_PROVIDER", "local").lower()

    try:
        answer = _call_groq(messages) if provider == "groq" else _call_local(messages)
    except Exception as e:
        raise RuntimeError(f"LLM request failed ({provider}): {e}") from e

    return answer.strip() or FALLBACK_MESSAGE


if __name__ == "__main__":
    from src.retriever import retrieve

    for q in [
        "What is the admission process for B.Tech?",
        "Does the institution help students find jobs?",
        "What is the hostel fee?",
        "Does the college offer scholarships?",
    ]:
        retrieved = retrieve(q)
        relevant = filter_relevant_records(q, retrieved)
        print(f"\nQ: {q}")
        print(f"Retrieved: {[r['question'] for r in retrieved]}")
        print(f"Kept:      {[r['question'] for r in relevant]}")
        print(f"A: {generate_answer(q, relevant)}")