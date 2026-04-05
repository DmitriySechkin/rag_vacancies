import json
import logging
from typing import Any

from langchain_core.documents import Document

from rag import config
from rag.chunking import MIN_CHUNK_CHARS, documents_from_single_vacancy
from rag.filter_catalog import load_catalog, merge_catalog_with_documents, save_catalog
from rag.graph_rag import load_search_stack
from rag.search_classes import BM25Searcher

logger = logging.getLogger(__name__)


def _next_vacancy_id_and_chunk_start(existing: list[Document]) -> tuple[int, int]:
    """
    cледующий vacancy id и начальный chunk_id для новых чанков"""
    if not existing:
        return 1, 0
    max_vid = max(int((d.metadata or {}).get("id") or 0) for d in existing)
    chunk_ids = [
        int((d.metadata or {})["chunk_id"])
        for d in existing
        if (d.metadata or {}).get("chunk_id") is not None
    ]
    max_cid = max(chunk_ids) if chunk_ids else -1
    return max_vid + 1, max_cid + 1


def _write_index_meta(num_chunks: int) -> None:
    meta = {
        "num_chunks": num_chunks,
        "embeddings_model": config.GIGACHAT_EMBEDDINGS_MODEL,
        "chunk_max_chars": config.CHUNK_MAX_CHARS,
        "chunk_overlap_chars": config.CHUNK_OVERLAP_CHARS,
    }
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.INDEX_META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=True, indent=2)


def add_vacancy_to_indices(
    name: str,
    professional_role_name: str,
    description: str,
) -> dict[str, Any]:
    """
    Добавляет вакансию в faiss через add_documents + save и пересобирает BM25 по всем чанкам.
    Требуется GIGACHAT_API_KEY (эмбеддинги при add_documents).
    Возвращает словарь с полями vacancy_id, num_new_chunks, total_chunks.
    """

    if not config.GIGACHAT_API_KEY:
        raise RuntimeError("Задайте GIGACHAT_API_KEY для эмбеддингов новых чанков")

    store, _bm25_old, _reranker = load_search_stack()
    existing = store.get_documents()
    next_vid, chunk_id_start = _next_vacancy_id_and_chunk_start(existing)

    row = {
        "id": next_vid,
        "name": name.strip(),
        "professional_role_name": professional_role_name.strip(),
        "description_all": description.strip(),
        "professional_role_id": 0,
    }

    new_chunks = documents_from_single_vacancy(row, chunk_id_start=chunk_id_start)

    if not new_chunks:
        raise ValueError(
            "После разбиения не осталось чанков (описание слишком короткое или пустое). "
            f"Минимум около {MIN_CHUNK_CHARS} символов содержательного текста."
        )

    store.add_documents(new_chunks)
    store.save(str(config.FAISS_LANGCHAIN_DIR))
    logger.info("В FAISS добавлено чанков: %s, vacancy_id=%s", len(new_chunks), next_vid)

    all_chunks = existing + new_chunks
    BM25Searcher(str(config.BM25_SEARCHER_PKL)).build_index(all_chunks)
    logger.info("BM25 пересобран, всего чанков: %s", len(all_chunks))

    _write_index_meta(len(all_chunks))

    save_catalog(merge_catalog_with_documents(load_catalog(), store))
    logger.info("Справочник фильтров обновлён: %s", config.FILTER_CATALOG_PATH)

    return {
        "vacancy_id": next_vid,
        "num_new_chunks": len(new_chunks),
        "total_chunks": len(all_chunks),
    }
