import json
import logging
import os
import re
from typing import Any, List

from dotenv import load_dotenv
from gigachat import GigaChat
from gigachat.models import Chat, Messages, MessagesRole
from langchain_core.language_models.chat_models import BaseChatModel

load_dotenv()

GIGACHAT_API_KEY = os.getenv("GIGACHAT_API_KEY", "")
GIGACHAT_MODEL = os.getenv("GIGACHAT_MODEL", "GigaChat-2-Max")
GIGACHAT_SCOPE = os.getenv("GIGACHAT_SCOPE", os.getenv("GIGACHAT_MODEL_SCOPE", "GIGACHAT_API_B2B"))


def get_chat_model() -> BaseChatModel:
    """Модель чата GigaChat (пакет langchain-gigachat, поддержка bind_tools)."""
    from langchain_gigachat.chat_models import GigaChat

    return GigaChat(
        credentials=GIGACHAT_API_KEY,
        scope=GIGACHAT_SCOPE,
        verify_ssl_certs=False,
        model=GIGACHAT_MODEL,
        timeout=120.0,
    )


def generate_with_gigachat(
    prompt: str,
    *,
    model_name: str | None = None,
    system_prompt: str | None = None,
) -> str:
    """Генерирует ответ через нативный GigaChat API.

    Создаёт временное подключение к GigaChat, отправляет промпт с системным
    сообщением и возвращает текстовый ответ модели.

    Args:
        prompt: текст пользовательского запроса.
        model_name: название модели (по умолчанию из конфига).
        system_prompt: системное сообщение (по умолчанию — HR-аналитик).

    Returns:
        Текстовый ответ от GigaChat.
    """
    model_name = model_name or GIGACHAT_MODEL
    system_prompt = system_prompt or "Ты опытный HR-аналитик. Отвечай на русском языке."
    messages = [
        Messages(role=MessagesRole.SYSTEM, content=system_prompt),
        Messages(role=MessagesRole.USER, content=prompt),
    ]
    with GigaChat(
        credentials=GIGACHAT_API_KEY,
        scope=GIGACHAT_SCOPE,
        verify_ssl_certs=False,
        model=model_name,
        timeout=120.0,
    ) as giga:
        response = giga.chat(Chat(messages=messages))
    return response.choices[0].message.content.strip()


def _parse_json_object(text: str) -> dict[str, Any]:
    """Извлекает и парсит первый JSON-объект из текста ответа LLM.

    Ищет паттерн ``{...}`` в тексте, извлекает его и десериализует.
    Позволяет LLM возвращать JSON с пояснениями до и после объекта.

    Args:
        text: сырой текст ответа от LLM.

    Returns:
        Распарсенный словарь.

    Raises:
        json.JSONDecodeError: если JSON не найден или невалиден.
    """
    text = text.strip()
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        text = m.group(0)
    return json.loads(text)


def analyze_role_filters_only(user_query: str, allowed_roles: List[str]) -> List[str]:
    """
    Подмножество professional_role_name строго из справочника.
    Пустой список — общий запрос по всем вакансиям (без фильтра по роли).
    """

    roles_json = json.dumps(allowed_roles, ensure_ascii=False)
    logging.info(f"Извлечено наименований проф ролей для фильтра - {len(roles_json)}")
    logging.info(f"первые 4 элемента - {allowed_roles[:4]}")

    prompt = f"""Проанализируй запрос пользователя о вакансиях и выбери фильтр по профессиональной роли.

Допустимые названия профессиональных ролей (professional_role_name), ТОЛЬКО из этого списка:
{roles_json}

Правила:
- Включай в role_allowlist только строки из списка дословно.
- Если запрос общий (обзор по всем вакансиям, без привязки к конкретной роли/направлению из списка) — верни пустой массив role_allowlist.
- Если пользователь явно или неявно сужает область к одной или нескольким ролям из списка — включи только их.
- Ответь ТОЛЬКО одним JSON-объектом: {{"role_allowlist": [...]}}

Запрос пользователя:
{user_query}
"""

    raw = generate_with_gigachat(
        prompt,
        system_prompt="Ты помощник для извлечения фильтра по роли. Отвечай только валидным JSON без пояснений.",
    )
    data = _parse_json_object(raw)
    roles_set = frozenset(allowed_roles)
    return [x for x in data.get("role_allowlist", []) if isinstance(x, str) and x in roles_set]


def rephrase_queries_for_search(user_query: str, n: int) -> List[str]:
    """Оригинальный запрос плюс до n переформулировок для мультизапросного поиска."""

    q0 = user_query.strip()
    if n <= 0:
        return [q0] if q0 else []
    prompt = f"""Твоя задача — написать ровно {n} разных формулировок этого вопроса для поиска фрагментов в базе вакансий.
Переформулируй с разных точек зрения (синонимы, другой фокус), на русском.
Напиши ТОЛЬКО варианты, по одной на строку. Не нумеруй. Не отвечай на сам вопрос.
-----------
{user_query}
"""
    raw = generate_with_gigachat(
        prompt,
        system_prompt="Ты помощник для поиска. Следуй формату: только строки вопросов.",
    )
    lines = [ln.strip() for ln in re.split(r"\n+", raw) if ln.strip()]
    seen: set[str] = {q0.lower()} if q0 else set()
    extra: List[str] = []
    for ln in lines:
        key = ln.lower()
        if key in seen:
            continue
        seen.add(key)
        extra.append(ln)
        if len(extra) >= n:
            break
    return ([q0] + extra) if q0 else extra
