import json
import logging
from pathlib import Path
from typing import Any

from rag import config
from rag.search_classes import FAISSVectorStore

logger = logging.getLogger(__name__)


def build_catalog_from_store(store: FAISSVectorStore) -> dict[str, list[str]]:
    """Собирает каталог уникальных профессиональных ролей из FAISS хранилища.

    Извлекает все документы из хранилища, собирает уникальные значения
    ``professional_role_name`` и возвращает отсортированный список.

    Args:
        store: объект FAISSVectorStore с загруженным индексом.

    Returns:
        Словарь ``{"roles": [sorted_role_names]}``.
    """
    docs = store.get_documents()
    roles: set[str] = set()
    for d in docs:
        m = d.metadata or {}
        r = (m.get("professional_role_name") or "").strip()
        if r:
            roles.add(r)
    return {"roles": sorted(roles)}


def truncate_catalog(catalog: dict[str, list[str]]) -> dict[str, list[str]]:
    """Обрезает каталог ролей до максимального числа элементов из конфигурации.

    Если число ролей превышает ``FILTER_CATALOG_MAX_ITEMS``, возвращается
    усечённая копия с предупреждением в логе.

    Args:
        catalog: исходный каталог ролей.

    Returns:
        Каталог с обрезанным списком ролей.
    """
    max_items = config.FILTER_CATALOG_MAX_ITEMS
    roles = catalog.get("roles", [])
    if len(roles) > max_items:
        logger.warning(
            "Каталог фильтров обрезан до %s элементов на поле (было titles=%s roles=%s)",
            max_items,
            len(roles),
        )
    return {
        "roles": roles[:max_items],
    }


def save_catalog(catalog: dict[str, list[str]], path: Path | None = None) -> None:
    """Сохраняет каталог ролей в JSON-файл.

    Args:
        catalog: каталог для сохранения.
        path: путь к файлу (по умолчанию из конфигурации).
    """
    path = path or config.FILTER_CATALOG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(catalog, f, ensure_ascii=False, indent=2)


def load_catalog(path: Path | None = None) -> dict[str, list[str]]:
    """Загружает каталог ролей из JSON-файла.

    Если файл не найден, возвращается пустой каталог ``{"roles": []}``.

    Args:
        path: путь к файлу каталога (по умолчанию из конфигурации).

    Returns:
        Словарь с ключом ``"roles"`` и списком названий ролей.
    """
    path = path or config.FILTER_CATALOG_PATH
    if not path.is_file():
        return {"roles": []}
    with open(path, encoding="utf-8") as f:
        data: Any = json.load(f)
    return {
        "roles": list(data.get("roles", [])),
    }


def merge_catalog_with_documents(catalog: dict[str, list[str]], store: FAISSVectorStore) -> dict[str, list[str]]:
    """Объединяет существующий каталог с ролями из текущего FAISS хранилища.

    Берёт объединение ролей из переданного каталога и актуальных документов
    в хранилище, возвращает отсортированный результат.

    Args:
        catalog: существующий каталог ролей.
        store: FAISS хранилище с текущими документами.

    Returns:
        Объединённый каталог ``{"roles": [...]}``.
    """
    fresh = build_catalog_from_store(store)
    roles = set(catalog.get("roles", [])) | set(fresh["roles"])
    return {"roles": sorted(roles)}
