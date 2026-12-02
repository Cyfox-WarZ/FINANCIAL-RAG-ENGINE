import numpy as np
from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL


def load_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL)


def embed_documents(model, documents):
    texts = [document["text"] for document in documents]

    embeddings = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    return np.ascontiguousarray(
        embeddings, dtype=np.float32
    )


def embed_query(model, query):
    embedding = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    return np.ascontiguousarray(
        embedding, dtype=np.float32
    )
