import time

from config import (
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP
)

from rag.ingestion import load_documents
from rag.embeddings import (
    load_embedding_model,
    embed_documents
)
from rag.vector_store import (
    build_index,
    save_index,
    load_index
)


def main():
    start = time.perf_counter()

    print("STEP 1: Loading financial documents")
    documents = load_documents()

    print(f"Total chunks: {len(documents)}")

    print("\nSTEP 2: Loading embedding model")
    model = load_embedding_model()

    print("\nSTEP 3: Generating embeddings")
    embedding_start = time.perf_counter()

    embeddings = embed_documents(model, documents)

    embedding_time = time.perf_counter() - embedding_start

    print(f"Embedding shape: {embeddings.shape}")
    print(f"Embedding time: {embedding_time:.2f} seconds")

    print("\nSTEP 4: Building FAISS index")
    index = build_index(embeddings)

    info = {
        "embedding_model": EMBEDDING_MODEL,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "dimension": int(embeddings.shape[1]),
        "total_chunks": len(documents),
        "total_filings": len({
            (d["ticker"], d["fiscal_year"])
            for d in documents
        }),
        "embedding_time_seconds": round(embedding_time, 2)
    }

    print("\nSTEP 5: Saving index and metadata")
    save_index(index, documents, info)

    print("\nSTEP 6: Verifying saved index")
    saved_index, saved_docs, _ = load_index()

    print(f"Saved vectors: {saved_index.ntotal}")
    print(f"Saved documents: {len(saved_docs)}")
    print(f"Vector dimension: {saved_index.d}")

    elapsed = time.perf_counter() - start

    print(f"\nTotal build time: {elapsed:.2f} seconds")
    print("INDEX BUILD COMPLETE")


if __name__ == "__main__":
    main()
