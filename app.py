import logging
import os

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

load_dotenv()

gigachat_api_key = os.getenv("GIGACHAT_API_KEY", "")

from rag import config
from rag.add_to_index import add_vacancy_to_indices
from rag.graph_rag import build_rag_graph, last_assistant_text, load_search_stack
from rag.logging_config import setup_pipeline_file_logging
from rag.pipeline_trace import trace_begin, trace_end, trace_event, trace_graph_message


@st.cache_resource
def get_rag_graph(_graph_build_version: int = 2):
    if not config.rag_index_ready():
        logging.warning("Индекс RAG не найден (get_rag_graph).")
        return None
    try:
        store, bm25, reranker = load_search_stack()
        return build_rag_graph(store, bm25, reranker)
    except Exception as e:
        logging.exception("Ошибка сборки графа RAG: %s", e)
        raise


def _run_graph_with_status(graph, initial: dict, status) -> dict | None:
    final_state: dict | None = None
    prev_tool_count = 0
    prev_ai = 0
    prev_msg_len = 0
    first = True
    cfg = {"recursion_limit": 40}

    for state in graph.stream(initial, stream_mode="values", config=cfg):
        final_state = state
        if first:
            status.write("Обработка запроса…")
            first = False
        msgs = list(state.get("messages") or [])
        if len(msgs) > prev_msg_len:
            for idx in range(prev_msg_len, len(msgs)):
                trace_graph_message(idx, msgs[idx])
            prev_msg_len = len(msgs)
        tc = sum(1 for m in msgs if isinstance(m, ToolMessage))
        if tc > prev_tool_count:
            status.write("RAG: фильтр по роли, мультизапрос (если включён), поиск, реранкинг")
            prev_tool_count = tc
        ac = sum(1 for m in msgs if isinstance(m, AIMessage))
        if ac > prev_ai and prev_tool_count > 0:
            status.write("Формирование ответа…")
            prev_ai = ac
        elif ac > prev_ai:
            prev_ai = ac

    return final_state


if __name__ == "__main__":
    st.set_page_config(page_title="HR RAG — вакансии", layout="wide")
    st.title("HR-ассистент по вакансиям")
    setup_pipeline_file_logging()

    index_ready = config.rag_index_ready()
    graph = get_rag_graph()
    if graph is None:
        st.error(
            "Индекс не найден. Соберите его командой:\n\n"
            "`python scripts/build_index.py`\n\n"
            f"Ожидаются `{config.FAISS_LANGCHAIN_DIR}` и `{config.BM25_SEARCHER_PKL}`."
        )

    user_query = st.text_area("Задайте вопрос асситенту:", height=120)
    col1, col2, col3 = st.columns(3)
    with col1:
        top_k = st.slider("Число источников после реранкинга", 3, 15, 8)
    with col2:
        show_chunks = st.checkbox("Показать извлечённые фрагменты", value=True)
    with col3:
        multi_mode = st.radio(
            "Мультизапрос при поиске",
            options=["off", "on"],
            format_func=lambda x: "Выключен" if x == "off" else "Включён",
            horizontal=True,
        )

    if st.button("Найти и ответить"):
        if not user_query.strip():
            st.warning("Введите вопрос.")
        elif not gigachat_api_key:
            st.error("Добавьте GIGACHAT_API_KEY в .env")
        elif graph is not None:
            q = user_query.strip()
            trace_begin()
            trace_event(
                "ui_submit",
                query_chars=len(q),
                top_k=top_k,
                multi_query_mode=multi_mode,
                show_chunks=show_chunks,
            )
            debug_events: list[dict] = []
            initial = {
                "messages": [HumanMessage(content=q)],
                "query": q,
                "top_k": top_k,
                "use_multi_query": multi_mode == "on",
            }
            out_state: dict | None = None
            try:
                with st.status("Выполнение запроса…", expanded=True) as status_box:
                    out_state = _run_graph_with_status(graph, initial, status_box)
                    try:
                        status_box.update(label="Готово", state="complete")
                    except Exception:
                        pass
            finally:
                debug_events = trace_end()

            if out_state is not None:
                msgs = list(out_state.get("messages") or [])
                answer = last_assistant_text(msgs)
                used_tool = any(isinstance(m, ToolMessage) for m in msgs)
                if answer:
                    st.subheader("Ответ HR-ассистента")
                    st.write(answer)
                elif not used_tool:
                    st.info("Ответ сформирован без обращения к индексу.")
                else:
                    st.warning("Не удалось извлечь текст ответа из истории сообщений.")

                if used_tool and show_chunks:
                    with st.expander("Извлечённые фрагменты (контекст поиска)", expanded=False):
                        for m in reversed(msgs):
                            if isinstance(m, ToolMessage) and m.name == "search_vacancies_knowledge":
                                content = m.content if isinstance(m.content, str) else str(m.content)
                                st.write(content[:12000] + ("…" if len(content) > 12000 else ""))
                                break

            if debug_events:
                with st.expander("Отладка и трассировка", expanded=False):
                    st.caption(
                        "События пайплайна без текстов документов. Полный лог: "
                        f"`{config.PIPELINE_LOG_FILE}` (переменная `RAG_PIPELINE_LOG`)."
                    )
                    st.json(debug_events)

    if index_ready:
        st.divider()
        with st.expander("Добавить вакансию в индекс", expanded=False):
            st.caption("Инкрементальное добавление: FAISS + пересборка BM25.")
            with st.form("add_vacancy"):
                add_title = st.text_input("Название вакансии", key="add_title")
                add_role = st.text_input("Название профессиональной роли", key="add_role")
                add_desc = st.text_area("Описание вакансии", height=160, key="add_desc")
                add_submitted = st.form_submit_button("Добавить в индекс")
        if add_submitted:
            errs = []
            if not (add_title or "").strip():
                errs.append("Укажите название вакансии.")
            if not (add_role or "").strip():
                errs.append("Укажите название профессиональной роли.")
            if not (add_desc or "").strip():
                errs.append("Укажите описание вакансии.")
            if errs:
                for e in errs:
                    st.error(e)
            elif not gigachat_api_key:
                st.error("Добавьте GIGACHAT_API_KEY в .env (нужен для эмбеддингов новых чанков).")
            else:
                try:
                    with st.spinner("Добавление в FAISS и пересборка BM25..."):
                        result = add_vacancy_to_indices(
                            name=add_title.strip(),
                            professional_role_name=add_role.strip(),
                            description=add_desc.strip(),
                        )
                    st.cache_resource.clear()
                    st.success(
                        f"Добавлено: vacancy_id={result['vacancy_id']}, "
                        f"новых чанков: {result['num_new_chunks']}, "
                        f"всего чанков в индексе: {result['total_chunks']}."
                    )
                except ValueError as e:
                    st.error(str(e))
                except RuntimeError as e:
                    st.error(str(e))
                except Exception as e:
                    st.error(f"Ошибка при добавлении: {e}")
