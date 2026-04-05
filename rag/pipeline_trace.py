import json
import logging
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

_logger = logging.getLogger("rag.pipeline")

_TRACE: ContextVar[list[dict[str, Any]] | None] = ContextVar("rag_pipeline_trace", default=None)


def trace_begin() -> None:
    """Инициализирует буфер трассировки для нового запроса.

    Должен вызываться в начале обработки каждого запроса для создания
    нового списка событий.
    """
    _TRACE.set([])

def trace_end() -> list[dict[str, Any]]:
    """Завершает трассировку и возвращает накопленные события.

    Сбрасывает буфер в ``None`` и возвращает копию списка событий.

    Returns:
        Список словарей с событиями пайплайна.
    """
    buf = _TRACE.get()
    _TRACE.set(None)
    return list(buf or [])


def trace_event(kind: str, **data: Any) -> None:
    """добавить событие и записать краткую строку в лог """
    buf = _TRACE.get()
    row: dict[str, Any] = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "kind": kind,
    }
    for k, v in data.items():
        row[k] = _sanitize_value(v)
    if buf is not None:
        buf.append(row)
    try:
        _logger.info("%s %s", kind, json.dumps(_for_log_line(row), ensure_ascii=False))
    except Exception:
        _logger.info("%s %s", kind, row)


def _for_log_line(row: dict[str, Any]) -> dict[str, Any]:
    """Подготавливает сокращённую версию события для лог-строки.

    Исключает поле ``ts`` (временная метка уже есть в формате лога).

    Args:
        row: полное событие с временной меткой.

    Returns:
        Словарь без поля ``ts``.
    """
    out: dict[str, Any] = {}
    for k, v in row.items():
        if k == "ts":
            continue
        out[k] = v
    return out


def _sanitize_value(v: Any, *, max_str: int = 400, max_list: int = 40) -> Any:
    """Ограничивает размер значения для безопасного логирования.

    Строки обрезаются до ``max_str`` символов, списки — до ``max_list``
    элементов. Словари обрабатываются рекурсивно. Примитивы возвращаются
    без изменений.

    Args:
        v: произвольное значение.
        max_str: максимальная длина строки.
        max_list: максимальная длина списка.

    Returns:
        Безопасное для логирования значение.
    """
    if v is None or isinstance(v, (bool, int, float)):
        return v
    if isinstance(v, str):
        if len(v) > max_str:
            return v[:max_str] + f"…(+{len(v) - max_str} симв.)"
        return v
    if isinstance(v, list):
        return [_sanitize_value(x, max_str=max_str, max_list=max_list) for x in v[:max_list]] + (
            [f"… ещё {len(v) - max_list}"] if len(v) > max_list else []
        )
    if isinstance(v, dict):
        return {str(k): _sanitize_value(val, max_str=max_str, max_list=max_list) for k, val in v.items()}
    return str(v)[:max_str]


def trace_graph_message(index: int, m: BaseMessage) -> None:
    """пишет в лог одно сообщение из обновлений графа"""
    if isinstance(m, HumanMessage):
        c = m.content
        s = c if isinstance(c, str) else str(c)
        trace_event(
            "agent_message",
            index=index,
            role="human",
            content_chars=len(s),
        )
    elif isinstance(m, AIMessage):
        tc = getattr(m, "tool_calls", None) or []
        c = m.content
        s = c if isinstance(c, str) else str(c)
        tools_payload = []

        for call in tc:
            if not isinstance(call, dict):
                continue
            args = call.get("args")
            tools_payload.append(
                {
                    "name": call.get("name"),
                    "id": call.get("id"),
                    "arg_keys": list(args.keys()) if isinstance(args, dict) else None,
                }
            )

        trace_event(
            "agent_message",
            index=index,
            role="assistant",
            content_chars=len(s),
            tool_calls=tools_payload,
        )

    elif isinstance(m, ToolMessage):
        c = m.content
        s = c if isinstance(c, str) else str(c)
        trace_event(
            "agent_message",
            index=index,
            role="tool",
            tool_name=m.name,
            result_chars=len(s),
        )
