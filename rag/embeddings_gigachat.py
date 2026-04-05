from langchain_gigachat.embeddings import GigaChatEmbeddings
from langchain_core.embeddings import Embeddings
from rag import config


def get_gigachat_embeddings() -> Embeddings:
    """Создаёт и возвращает объект GigaChat Embeddings для векторизации текста.

    Инициализирует ``GigaChatEmbeddings`` с параметрами из конфигурации
    (API-ключ, scope, модель, timeout).

    Returns:
        Объект ``Embeddings`` для получения векторных представлений текста.

    Raises:
        RuntimeError: если не задан ``GIGACHAT_API_KEY``.
    """
    if not config.GIGACHAT_API_KEY:
        raise RuntimeError("GIGACHAT_API_KEY is not set")

    inner = GigaChatEmbeddings(
        credentials=config.GIGACHAT_API_KEY,
        scope=config.GIGACHAT_SCOPE,
        verify_ssl_certs=False,
        model=config.GIGACHAT_EMBEDDINGS_MODEL,
        timeout=120.0,
    )

    return inner
