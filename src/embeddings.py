import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"
_model = None


def get_model() -> SentenceTransformer:
    """Load the embedding model once and reuse it."""
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed_texts(texts: list[str], batch_size: int = 32) -> np.ndarray:
    """Embed a list of texts. Vectors are normalized, so a dot product equals cosine similarity."""
    model = get_model()
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vectors.astype("float32")


def embed_query(query: str) -> np.ndarray:
    """Embed one user question with the same model used for the documents."""
    return embed_texts([query])


if __name__ == "__main__":
    from src.data_loader import clean_dataset, load_dataset
    from src.preprocessing import build_documents

    raw = load_dataset("data/college_faq.csv")
    cleaned, _ = clean_dataset(raw)
    docs = build_documents(cleaned)

    doc_vectors = embed_texts([d["text"] for d in docs])
    print("Embedding matrix shape:", doc_vectors.shape)

    # Quick sanity check: which documents are closest to a paraphrased question?
    for question in ["Which programs can students study?", "What is the weather today?"]:
        scores = (doc_vectors @ embed_query(question).T).ravel()
        print(f"\nQuestion: {question}")
        for i in scores.argsort()[::-1][:3]:
            print(f"  {scores[i]:.3f}  {docs[i]['question']}")