import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
LOG_DIR = PROJECT_ROOT / "logs"
PIPELINE_LOG_FILE = Path(os.getenv("RAG_PIPELINE_LOG", str(LOG_DIR / "hr_pipeline.log")))

_db = os.getenv("VACANCIES_DB_PATH") or os.getenv("DB_PATH")
DB_PATH = Path(_db) if _db else PROJECT_ROOT / "vacancies_hh.db"

INDEX_META_PATH = DATA_DIR / "index_meta.json"
FILTER_CATALOG_PATH = DATA_DIR / "filter_catalog.json"
FAISS_LANGCHAIN_DIR = DATA_DIR / "faiss_index"
BM25_SEARCHER_PKL = DATA_DIR / "bm25_searcher.pkl"

GIGACHAT_API_KEY = os.getenv("GIGACHAT_API_KEY", "")
GIGACHAT_MODEL = os.getenv("GIGACHAT_MODEL", "GigaChat-2-Max")
GIGACHAT_SCOPE = os.getenv("GIGACHAT_SCOPE", os.getenv("GIGACHAT_MODEL_SCOPE", "GIGACHAT_API_B2B"))
GIGACHAT_EMBEDDINGS_MODEL = os.getenv(
    "GIGACHAT_EMBEDDINGS_MODEL",
    os.getenv("GIGACHAT_EMBEDDING_MODEL", "Embeddings"),
)

CHUNK_MAX_CHARS = int(os.getenv("RAG_CHUNK_MAX_CHARS", "2000"))
CHUNK_OVERLAP_CHARS = int(os.getenv("RAG_CHUNK_OVERLAP_CHARS", "150"))

RRF_K = int(os.getenv("RAG_RRF_K", "60"))
TOP_K_DENSE = int(os.getenv("RAG_TOP_K_DENSE", "50"))
TOP_K_LEXICAL = int(os.getenv("RAG_TOP_K_LEXICAL", "50"))
RERANK_POOL = int(os.getenv("RAG_RERANK_POOL", "24"))
BM25_FILTER_OVERSAMPLE = int(os.getenv("RAG_BM25_FILTER_OVERSAMPLE", "4"))
FAISS_FILTER_FETCH_MULT = int(os.getenv("RAG_FAISS_FILTER_FETCH_MULT", "20"))
FILTER_CATALOG_MAX_ITEMS = int(os.getenv("RAG_FILTER_CATALOG_MAX_ITEMS", "2000"))
MULTI_QUERY_VARIANTS = int(os.getenv("RAG_MULTI_QUERY_VARIANTS", "3"))


def rag_index_ready() -> bool:
    return (
        FAISS_LANGCHAIN_DIR.is_dir()
        and (FAISS_LANGCHAIN_DIR / "index.faiss").is_file()
        and BM25_SEARCHER_PKL.is_file()
    )
