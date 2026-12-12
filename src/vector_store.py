import pickle
from pathlib import Path

import faiss
import numpy as np

from src.data_loader import clean_dataset, load_dataset
from src.embeddings import embed_texts
from src.preprocessing import build_documents

DATASET_PATH = "data/college_faq.csv"
INDEX_PATH = Path("data/faq.index")
DOCS_PATH = Path("data/docs.pkl")


def build_index(vectors: np.ndarray) -> faiss.IndexFlatIP:
    """Create a FAISS index and add all document vectors."""
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def save_store(index: faiss.Index, docs: list[dict]) -> None:
    INDEX_PATH.parent.mkdir(exist_ok=True)
    faiss.write_index(index, str(INDEX_PATH))
    with open(DOCS_PATH, "wb") as f:
        pickle.dump(docs, f)


def load_store() -> tuple[faiss.Index, list[dict]]:
    index = faiss.read_index(str(INDEX_PATH))
    with open(DOCS_PATH, "rb") as f:
        docs = pickle.load(f)
    return index, docs


def get_store(dataset_path: str = DATASET_PATH, rebuild: bool = False):
    """Load the saved index, or build it if missing, outdated, or rebuild=True."""
    saved = INDEX_PATH.exists() and DOCS_PATH.exists()
    outdated = saved and Path(dataset_path).stat().st_mtime > INDEX_PATH.stat().st_mtime

    if saved and not outdated and not rebuild:
        return load_store()

    raw = load_dataset(dataset_path)
    cleaned, _ = clean_dataset(raw)
    docs = build_documents(cleaned)
    vectors = embed_texts([d["text"] for d in docs])
    index = build_index(vectors)
    save_store(index, docs)
    return index, docs


if __name__ == "__main__":
    from src.embeddings import embed_query

    index, docs = get_store(rebuild=True)
    print(f"Vectors in index: {index.ntotal}, dimension: {index.d}")
    assert index.ntotal == len(docs), "Index and documents are out of sync!"

    for question in [
        "Does the institution help students find jobs?",
        "What is the weather today?",
    ]:
        scores, ids = index.search(embed_query(question), 3)
        print(f"\nQuestion: {question}")
        for score, i in zip(scores[0], ids[0]):
            print(f"  {score:.3f}  {docs[i]['question']}")