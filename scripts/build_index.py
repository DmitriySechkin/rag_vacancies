import json
import logging
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag import config
from rag.chunking import documents_from_db_rows
from rag.filter_catalog import build_catalog_from_store, save_catalog
from rag.logging_config import setup_logging
from rag.embeddings_gigachat import get_gigachat_embeddings
from rag.search_classes import BM25Searcher, FAISSVectorStore

logger = logging.getLogger(__name__)


def fetch_vacancies(conn: sqlite3.Connection) -> list[dict]:
    """Загружает все вакансии с непустыми описаниями из SQLite базы данных.

    Динамически проверяет наличие колонки ``professional_role_name``
    для обратной совместимости со старыми схемами БД.

    Args:
        conn: подключение к SQLite базе данных.

    Returns:
        Список словарей с полями: ``id``, ``name``, ``professional_role_id``,
        ``professional_role_name`` (или ``NULL``), ``description_all``.
    """
    cur = conn.cursor()
    cols_pragma = {r[1] for r in cur.execute("PRAGMA table_info(vacancies)").fetchall()}
    prn = "professional_role_name" if "professional_role_name" in cols_pragma else "NULL AS professional_role_name"
    cur.execute(
        f"""
        SELECT id, name, professional_role_id, {prn}, description_all
        FROM vacancies
        WHERE description_all IS NOT NULL AND TRIM(description_all) != ''
        ORDER BY id
        """
    )
    cols = [d[0] for d in cur.description]
    rows = []
    for tup in cur.fetchall():
        rows.append(dict(zip(cols, tup)))
    return rows


def main() -> None:
    """Главная функция построения поисковых индексов.

    Загружает вакансии из БД, выполняет чанкинг, строит FAISS и BM25
    индексы, сохраняет каталог фильтров и метаданные индекса.

    Raises:
        SystemExit: если файл базы данных вакансий не найден.
    """
    setup_logging()
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not config.DB_PATH.is_file():
        raise SystemExit(f"Database not found: {config.DB_PATH}")

    conn = sqlite3.connect(str(config.DB_PATH))
    try:
        db_rows = fetch_vacancies(conn)
    finally:
        conn.close()

    logger.info("Загружено вакансий из БД: %s", len(db_rows))
    documents = documents_from_db_rows(db_rows)
    logger.info("Чанков после split/merge/filter: %s", len(documents))

    embeddings = get_gigachat_embeddings()
    faiss_store = FAISSVectorStore(embeddings)
    logger.info("Сборка FAISS (LangChain) и эмбеддингов через GigaChat...")
    faiss_store.from_documents(documents, save_path=str(config.FAISS_LANGCHAIN_DIR))
    logger.info("FAISS сохранён в %s", config.FAISS_LANGCHAIN_DIR)
    save_catalog(build_catalog_from_store(faiss_store))
    logger.info("Справочник фильтров записан в %s", config.FILTER_CATALOG_PATH)

    bm25 = BM25Searcher(str(config.BM25_SEARCHER_PKL))
    bm25.build_index(documents)
    logger.info("BM25 сохранён в %s", config.BM25_SEARCHER_PKL)

    meta = {
        "num_chunks": len(documents),
        "embeddings_model": config.GIGACHAT_EMBEDDINGS_MODEL,
        "chunk_max_chars": config.CHUNK_MAX_CHARS,
        "chunk_overlap_chars": config.CHUNK_OVERLAP_CHARS,
    }
    with open(config.INDEX_META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=True, indent=2)
    logger.info("Мета записана в %s", config.INDEX_META_PATH)


if __name__ == "__main__":
    main()
