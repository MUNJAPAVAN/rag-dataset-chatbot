import pandas as pd

from src.data_loader import clean_dataset, load_dataset


def build_documents(df: pd.DataFrame) -> list[dict]:
    """Convert each cleaned row into a searchable document with source info."""
    has_category = "category" in df.columns
    documents = []

    for idx, row in df.iterrows():
        question = str(row["question"])
        answer = str(row["answer"])
        documents.append(
            {
                "doc_id": int(idx),
                "text": f"Question: {question} Answer: {answer}",
                "question": question,
                "answer": answer,
                "category": str(row["category"]) if has_category else "General",
                "source_row": int(row["source_row"]),
            }
        )
    return documents


if __name__ == "__main__":
    raw = load_dataset("data/college_faq.csv")
    cleaned, _ = clean_dataset(raw)
    docs = build_documents(cleaned)
    print(f"Total documents: {len(docs)}")
    print(docs[0])
    print(docs[-1])