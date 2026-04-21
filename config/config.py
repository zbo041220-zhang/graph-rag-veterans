import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DOCUMENTS_DIR = BASE_DIR / "documents"
VECTOR_DB_DIR = BASE_DIR / "vector_db"

os.makedirs(DOCUMENTS_DIR, exist_ok=True)
os.makedirs(VECTOR_DB_DIR, exist_ok=True)

DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")

QWEN_MODEL_NAME = "qwen-plus"
LLM_TEMPERATURE = 0.3

EMBEDDING_MODEL_NAME = "BAAI/bge-large-zh-v1.5"

EMBEDDING_MODEL_KWARGS = {"device": "cpu"}
ENCODE_KWARGS = {"normalize_embeddings": True}

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

CHUNK_METHOD = os.getenv("CHUNK_METHOD", "character")

SEMANTIC_BREAKPOINT_TYPE = os.getenv("SEMANTIC_BREAKPOINT_TYPE", "percentile")

FAISS_INDEX_NAME = "faiss_index"

SEARCH_K = 5

ENABLE_KEYWORD_SEARCH = True
ENABLE_RERANK = True
ENABLE_STRUCTURED_SEARCH = True

RERANK_MODEL_NAME = "BAAI/bge-reranker-large"
RERANK_TOP_K = 5

HYBRID_SEARCH_ALPHA = 0.5

STRUCTURED_DB_PATH = VECTOR_DB_DIR / "structured_data.db"

HF_MIRRORS = [
    "https://hf-mirror.com",
    "https://huggingface.cn", 
    "https://aliendao.cn/hf",
]

HF_ENDPOINT = os.getenv("HF_ENDPOINT", HF_MIRRORS[0])
os.environ["HF_ENDPOINT"] = HF_ENDPOINT
