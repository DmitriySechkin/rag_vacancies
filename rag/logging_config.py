
import logging
import os
from pathlib import Path

from rag import config


def setup_logging() -> None:
    """Настраивает базовое логирование для всего приложения.

    Уровень логирования берётся из переменной окружения ``LOG_LEVEL``
    (по умолчанию ``INFO``). Формат включает временную метку, уровень,
    имя логгера и сообщение.
    """
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def setup_pipeline_file_logging() -> None:
    """Файловый лог этапов RAG и чата (logger ``rag.pipeline``)."""
    log = logging.getLogger("rag.pipeline")
    log.setLevel(logging.INFO)
    path = Path(config.PIPELINE_LOG_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    for h in log.handlers:
        if isinstance(h, logging.FileHandler) and getattr(h, "baseFilename", None):
            try:
                if Path(h.baseFilename).resolve() == path.resolve():
                    return
            except OSError:
                continue
    fh = logging.FileHandler(path, encoding="utf-8")
    fh.setFormatter(
        logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    log.addHandler(fh)
    log.propagate = False
