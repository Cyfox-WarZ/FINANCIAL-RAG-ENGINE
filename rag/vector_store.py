import json
import faiss
import numpy as np

from config import STORAGE_DIR


INDEX_PATH = STORAGE_DIR / "index.faiss"
DOCUMENTS_PATH = STORAGE_DIR / "documents.json"
INFO_PATH = STORAGE_DIR / "index_info.json"


def build_index(embeddings):
    if embeddings.ndim != 2 or len(embeddings) == 0:
        raise ValueError("Invalid embeddings")

    embeddings = np.ascontiguousarray(
        embeddings, dtype=np.float32
    )

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    return index


def save_index(index, documents, info):
    if index.ntotal != len(documents):
        raise ValueError("Index and metadata counts differ")

    STORAGE_DIR.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(INDEX_PATH))

    DOCUMENTS_PATH.write_text(
        json.dumps(documents, ensure_ascii=False),
        encoding="utf-8"
    )

    INFO_PATH.write_text(
        json.dumps(info, indent=2),
        encoding="utf-8"
    )


def load_index():
    if not all(p.is_file() for p in [
        INDEX_PATH, DOCUMENTS_PATH, INFO_PATH
    ]):
        raise FileNotFoundError(
            "Index missing. Run python build_index.py first."
        )

    index = faiss.read_index(str(INDEX_PATH))

    documents = json.loads(
        DOCUMENTS_PATH.read_text(encoding="utf-8")
    )

    info = json.loads(
        INFO_PATH.read_text(encoding="utf-8")
    )

    if index.ntotal != len(documents):
        raise ValueError("Index and metadata counts differ")

    if index.d != info["dimension"]:
        raise ValueError("Embedding dimension mismatch")

    return index, documents, info
