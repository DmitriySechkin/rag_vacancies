from typing import Any, Dict, Iterable, List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag import config

NOTEBOOK_SEPARATORS: List[str] = [
    "Обязанности:",
    "Требования:",
    " Требования ",
    "Ключевые навыки:",
    "Для успешной работы необходимо:",
    "Что предлагаем:",
    "Что мы предлагаем:",
    "Что мы ожидаем от Вас:",
    "Условия и бонусы:",
    "ЧТО МЫ ПРЕДЛАГАЕМ:",
    "ЧТО НУЖНО ДЛЯ УСПЕШНОЙ РАБОТЫ:",
    "Какой опыт нужен для выполнения задач",
    "Что важно для нас:",
    "Что для нас важно: ",
    "Пожелания к кандидату:",
    " Мы ожидаем ",
    " Мы ожидаем: ",
    "Условия:",
    "Чем предстоит заниматься",
    " Основные задачи ",
    " КАРЬЕРА: ",
    "\n\n",
    "? ",
    "\n",
    ". ",
    "; ",
    " ",
    "",
]

MIN_CHUNK_CHARS = 100


def clean_title_from_text(text: str, title: str) -> str:
    """убирает заголовок вакансии из начала описания, если он там есть."""
    if title and text.startswith(title):
        text = text[len(title) :].lstrip("\n\r ")
    return text


def merge_short_chunks_robust(
    chunks: List[Document],
    *,
    min_chunk_size: int = 200,
    max_chunk_size: int | None = None,
) -> List[Document]:
    max_chunk_size = max_chunk_size if max_chunk_size is not None else config.CHUNK_MAX_CHARS
    for i in range(len(chunks) - 1):
        current_chunk = chunks[i]
        if not current_chunk or len(current_chunk.page_content) >= min_chunk_size:
            continue
        prev_chunk = chunks[max(0, i - 1)] if i > 0 else None
        next_chunk = chunks[min(len(chunks) - 1, i + 1)] if i < len(chunks) - 1 else None

        words = current_chunk.page_content.split()

        if prev_chunk and current_chunk.metadata["id"] == prev_chunk.metadata["id"]:
            words_to_add: List[str] = []
            remaining_words: List[str] = []
            for word in words:
                test_combined = prev_chunk.page_content + " " + " ".join(words_to_add + [word])
                if len(test_combined) <= max_chunk_size:
                    words_to_add.append(word)
                else:
                    remaining_words.append(word)
            if words_to_add:
                prev_chunk.page_content = prev_chunk.page_content + " " + " ".join(words_to_add)
            words = remaining_words

        if next_chunk and current_chunk.metadata["id"] == next_chunk.metadata["id"]:
            words_to_add = []
            remaining_words = []
            for word in reversed(words):
                test_combined = " ".join([word] + words_to_add) + " " + next_chunk.page_content
                if len(test_combined) <= max_chunk_size:
                    words_to_add.insert(0, word)
                else:
                    remaining_words.insert(0, word)
            if words_to_add:
                next_chunk.page_content = " ".join(words_to_add) + " " + next_chunk.page_content
            words = remaining_words

        if words:
            current_chunk.page_content = " ".join(words)
        else:
            current_chunk.page_content = ""
    return chunks


def _row_to_document(row: Dict[str, Any]) -> Document | None:
    desc = (row.get("description_all") or "").strip()
    if not desc:
        return None
    title = str(row.get("name") or "").strip()
    text = clean_title_from_text(desc, title)
    prn = row.get("professional_role_name")
    prn_str = str(prn).strip() if prn is not None else ""
    pr_id = row.get("professional_role_id")
    meta = {
        "id": int(row["id"]),
        "title": title,
        "professional_role_name": prn_str,
        "professional_role_id": int(pr_id) if pr_id is not None else 0,
    }
    return Document(page_content=text, metadata=meta)


def documents_from_db_rows(
    rows: Iterable[Dict[str, Any]],
    *,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> List[Document]:
    """
    Собирает чанки Document: split- merge коротких- фильтр по длине- chunk_id по порядку.
    """
    chunk_size = chunk_size if chunk_size is not None else config.CHUNK_MAX_CHARS
    chunk_overlap = chunk_overlap if chunk_overlap is not None else config.CHUNK_OVERLAP_CHARS

    base_docs: List[Document] = []
    for row in rows:
        d = _row_to_document(row)
        if d is not None:
            base_docs.append(d)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=NOTEBOOK_SEPARATORS,
    )
    split_chunks = splitter.split_documents(base_docs)
    merged = merge_short_chunks_robust(split_chunks, max_chunk_size=chunk_size)
    filtered = [ch for ch in merged if len(ch.page_content) >= MIN_CHUNK_CHARS]

    for i, ch in enumerate(filtered):
        ch.metadata = dict(ch.metadata)
        ch.metadata["chunk_id"] = i
    return filtered


def documents_from_single_vacancy(
    row: Dict[str, Any],
    *,
    chunk_id_start: int,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> List[Document]:
    """
    чанкинг одной вакансии
    """
    chunk_size = chunk_size if chunk_size is not None else config.CHUNK_MAX_CHARS
    chunk_overlap = chunk_overlap if chunk_overlap is not None else config.CHUNK_OVERLAP_CHARS

    base = _row_to_document(row)
    if base is None:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=NOTEBOOK_SEPARATORS,
    )
    split_chunks = splitter.split_documents([base])
    merged = merge_short_chunks_robust(split_chunks, max_chunk_size=chunk_size)
    filtered = [ch for ch in merged if len(ch.page_content) >= MIN_CHUNK_CHARS]

    for i, ch in enumerate(filtered):
        ch.metadata = dict(ch.metadata)
        ch.metadata["chunk_id"] = chunk_id_start + i
    return filtered
