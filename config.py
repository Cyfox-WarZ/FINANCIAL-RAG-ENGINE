from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
STORAGE_DIR = BASE_DIR / "storage"

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

PRIMARY_LLM = "gemini-3.5-flash-lite"
FALLBACK_LLM = "gemini-3.8-flash"

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150

RETRIEVAL_TOP_K = 20
RERANK_TOP_K = 5
