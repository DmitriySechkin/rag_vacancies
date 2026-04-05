from typing import Any, Dict, List, Sequence, Tuple, TypedDict
from rag.embeddings_gigachat import get_gigachat_embeddings

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.managed import RemainingSteps
from langgraph.prebuilt import InjectedState, create_react_agent
from typing_extensions import Annotated

from rag import config
from rag.filter_catalog import load_catalog, truncate_catalog, logger
from rag.llm import analyze_role_filters_only, get_chat_model, rephrase_queries_for_search
from rag.pipeline_trace import trace_event
from rag.search_classes import BM25Searcher, FAISSVectorStore, Reranker


def reciprocal_rank_fusion(
        ranked_lists: Sequence[Sequence[Tuple[int, float]]],
        *,
        k: int = 60,
        weights: Sequence[float] | None = None,
) -> Dict[int, float]:
    """Объединяет несколько ранжированных списков документов алгоритмом Reciprocal Rank Fusion.

    Каждый документ получает сумму весов / (k + rank) из каждого списка, где он присутствует.
    Результат — словарь {chunk_id: fused_score}, отсортированный по убыванию scores.

    Args:
        ranked_lists: последовательность списков ``[(chunk_id, score), ...]``,
            каждый уже отсортирован по релевантности.
        k: параметр сглаживания (по умолчанию 60).
        weights: веса для каждого списка (по умолчанию все равны 1.0).

    Returns:
        Словарь ``{chunk_id: fused_score}`` с объединёнными оценками.
    """
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    fused: Dict[int, float] = {}
    for w, lst in zip(weights, ranked_lists):
        for rank, (doc_id, _) in enumerate(lst, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + w / (k + rank)
    return fused


def _doc_from_bm25_hit(hit: dict[str, Any]) -> Document:
    """Создаёт ``Document`` из результата BM25 поиска.

    Args:
        hit: словарь с полями ``id``, ``chunk_id``, ``text``, ``title``,
            ``professional_role_name``, ``professional_role_id``.

    Returns:
        Объект ``Document`` с текстом и метаданными вакансии.
    """
    md = {
        "id": hit["id"],
        "chunk_id": hit["chunk_id"],
        "title": hit.get("title", ""),
        "professional_role_name": hit.get("professional_role_name") or "",
        "professional_role_id": int(hit.get("professional_role_id", 0)),
    }
    return Document(page_content=hit["text"], metadata=md)


def format_context_for_llm(docs: List[Document], max_chars: int = 12000) -> str:
    """Форматирует список документов в текстовый контекст для промпта LLM.

    Каждый документ оформляется как блок с номером источника, vacancy_id,
    названием роли и текстом. Общий размер ограничивается ``max_chars``.

    Args:
        docs: список документов из поиска.
        max_chars: максимальная длина итогог контекста в символах.

    Returns:
        Строка контекста для передачи в LLM.
    """
    parts: List[str] = []
    total = 0
    for i, doc in enumerate(docs, start=1):
        m = doc.metadata or {}
        vid = m.get("id", "")
        label = m.get("professional_role_name") or m.get("title", "")
        pr = m.get("professional_role_id", 0)
        block = (
            f"[Источник {i}] vacancy_id={vid} | {label} "
            f"(professional_role_id={pr})\n{doc.page_content}\n"
        )
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)
    return "\n".join(parts)


def build_rag_prompt(user_query: str, context: str) -> str:
    """Создаёт промпт для LLM из контекста поиска и запроса пользователя.

    Args:
        user_query: исходный вопрос пользователя.
        context: отформатированный контекст из ``format_context_for_llm``.

    Returns:
        Строка промпта для генерации ответа.
    """
    return f"""Контекст (описания вакансий):
{context}

Вопрос пользователя:
{user_query}
"""


def metadata_passes_role_filter(meta: dict[str, Any], role_allowlist: List[str]) -> bool:
    """Проверяет, проходит ли метаданные документа через фильтр по профессиональным ролям.

    Args:
        meta: словарь метаданных документа.
        role_allowlist: список разрешённых названий ролей (пустой — без фильтра).

    Returns:
        ``True``, если фильтр пройден или не задан.
    """
    roles_f = frozenset(role_allowlist) if role_allowlist else None
    r = (meta.get("professional_role_name") or "").strip()
    if roles_f is not None and r not in roles_f:
        return False
    return True


def _faiss_role_metadata_filter(role_allowlist: List[str]):
    """Создаёт функцию-фильтр метаданных для FAISS поиска по допустимым ролям.

    Args:
        role_allowlist: список разрешённых названий ролей.

    Returns:
        Функция ``filter(meta) -> bool`` или ``None`` если фильтр не задан.
    """
    if not role_allowlist:
        return None

    def filt(meta: dict[str, Any]) -> bool:
        return metadata_passes_role_filter(meta, role_allowlist)

    return filt


def _retrieve_hybrid_rrf_for_query(
        query: str,
        faiss_store: FAISSVectorStore,
        bm25: BM25Searcher,
        *,
        role_allowlist: List[str],
        top_k_dense: int | None = None,
        top_k_lexical: int | None = None,
        rrf_k: int | None = None,
        pool: int | None = None,
) -> Tuple[Dict[int, Document], Dict[int, float]]:
    """Выполняет гибридный поиск (FAISS + BM25) для одного запроса и объединяет результаты через RRF.

    Сначала извлекаются документы из FAISS (семантический поиск) и BM25
    (лексический поиск), затем они объединяются алгоритмом Reciprocal Rank Fusion.
    Возвращается пул лучших документов с их RRF-оценками.

    Args:
        query: текст поискового запроса.
        faiss_store: векторное хранилище FAISS.
        bm25: поисковик BM25.
        role_allowlist: фильтр по профессиональным ролям.
        top_k_dense: число результатов FAISS.
        top_k_lexical: число результатов BM25.
        rrf_k: параметр сглаживания RRF.
        pool: размер итогог пула документов.

    Returns:
        Кортеж ``(chunk_id -> Document, chunk_id -> rrf_score)``.
    """
    top_k_dense = top_k_dense or config.TOP_K_DENSE
    top_k_lexical = top_k_lexical or config.TOP_K_LEXICAL
    rrf_k = rrf_k or config.RRF_K
    pool = pool or config.RERANK_POOL

    ntotal = 1

    if faiss_store._db is not None:
        idx = getattr(faiss_store._db, "index", None)
        if idx is not None:
            ntotal = max(1, int(idx.ntotal))
    k_dense = max(1, min(top_k_dense, ntotal))
    meta_f = _faiss_role_metadata_filter(role_allowlist)
    dense_raw = faiss_store.search(
        query, k=k_dense, return_scores=True, metadata_filter=meta_f
    )
    assert isinstance(dense_raw, list)

    dense_order: List[Tuple[int, float]] = []
    chunk_to_doc: Dict[int, Document] = {}

    for doc, score in dense_raw:
        cid = doc.metadata.get("chunk_id")
        if cid is None:
            continue
        cid = int(cid)
        dense_order.append((cid, float(score)))
        chunk_to_doc[cid] = doc

    logger.info(f"Извлечено из faiss {len(dense_order)} записей")
    ra = role_allowlist if role_allowlist else None

    bm25_hits = bm25.search(
        query,
        limit=top_k_lexical,
        role_allowlist=list(ra) if ra else None,
    )

    lex_order: List[Tuple[int, float]] = []

    for h in bm25_hits:
        cid = h.get("chunk_id")
        if cid is None:
            continue
        cid = int(cid)
        lex_order.append((cid, float(h["score"])))
        if cid not in chunk_to_doc:
            chunk_to_doc[cid] = _doc_from_bm25_hit(h)
    logger.info(f"Извлечено из bm25 {len(lex_order)} записей")

    fused = reciprocal_rank_fusion([dense_order, lex_order], k=rrf_k, weights=[1.0, 1.0])
    ranked_ids = sorted(fused.keys(), key=lambda x: -fused[x])
    top_ctd: Dict[int, Document] = {}
    top_fused: Dict[int, float] = {}

    for cid in ranked_ids:
        if cid in chunk_to_doc and len(top_ctd) < pool:
            top_ctd[cid] = chunk_to_doc[cid]
            top_fused[cid] = fused[cid]

    logger.info(f"Извлечено после применения reciprocal {len(lex_order)} записей")

    return top_ctd, top_fused


def retrieve_hybrid_pool(
        queries: List[str],
        faiss_store: FAISSVectorStore,
        bm25: BM25Searcher,
        role_allowlist: List[str],
        top_k_dense: int | None = None,
        top_k_lexical: int | None = None,
        rrf_k: int | None = None,
        pool: int | None = None,
) -> List[Document]:
    """Выполняет гибридный поиск для нескольких переформулировок запроса.

    Для каждого запроса вызывается ``_retrieve_hybrid_rrf_for_query``,
    результаты объединяются по максимальному RRF-скор. Возвращается
    общий пул лучших документов.

    Args:
        queries: список переформулировок запроса.
        faiss_store: векторное хранилище FAISS.
        bm25: поисковик BM25.
        role_allowlist: фильтр по профессиональным ролям.
        top_k_dense: число результатов FAISS на один подзапрос.
        top_k_lexical: число результатов BM25 на один подзапрос.
        rrf_k: параметр сглаживания RRF.
        pool: максимальный размер итогог пула.

    Returns:
        Список документов, отсортированный по лучшей RRF-оценке.
    """
    pool = pool or config.RERANK_POOL
    all_docs: Dict[int, Document] = {}
    merged_rrf: Dict[int, float] = {}

    for q in queries:
        if not (q or "").strip():
            continue
        ctd, fused = _retrieve_hybrid_rrf_for_query(
            q.strip(),
            faiss_store,
            bm25,
            role_allowlist=role_allowlist,
            top_k_dense=top_k_dense,
            top_k_lexical=top_k_lexical,
            rrf_k=rrf_k,
            pool=pool,
        )
        all_docs.update(ctd)

        for cid, sc in fused.items():
            merged_rrf[cid] = max(merged_rrf.get(cid, 0.0), sc)
    ranked = sorted(merged_rrf.keys(), key=lambda x: -merged_rrf[x])
    out: List[Document] = []
    for cid in ranked:
        if cid in all_docs and len(out) < pool:
            out.append(all_docs[cid])
    return out


def rerank_pool(
        query: str,
        pool_docs: List[Document],
        reranker: Reranker,
        final_k: int,
) -> List[Tuple[Document, float]]:
    """Реранкинг пула документов через BERT кросс-энкодер.

    Args:
        query: исходный запрос пользователя.
        pool_docs: пул документов из гибридного поиска.
        reranker: объект реранкера.
        final_k: число лучших документов после реранкинга.

    Returns:
        Список кортежей ``(Document, score)`` отсортированный по убыванию scores.
    """
    if not pool_docs:
        return []
    k = min(final_k, len(pool_docs))
    return reranker.rerank(query, pool_docs, top_k=k)


def run_rag_search_tool_body(
        state: dict[str, Any],
        faiss_store: FAISSVectorStore,
        bm25: BM25Searcher,
        reranker: Reranker,
        *,
        search_focus: str = "",
) -> str:
    """Основная логика инструмента поиска вакансий: анализ ролей, мультизапрос, поиск, реранкинг.

    Извлекает последний запрос пользователя из состояния графа, анализирует
    необходимые профессиональные роли, выполняет гибридный поиск (с мультизапросом
    если включён), реранкинг и формирует текстовый контекст для LLM.

    Args:
        state: состояние LangGraph с сообщениями и настройками.
        faiss_store: векторное хранилище FAISS.
        bm25: поисковик BM25.
        reranker: объект реранкера.
        search_focus: краткая суть поиска (передаётся из ReAct-агента).

    Returns:
        Форматированный контекст для LLM или сообщение об ошибке.
    """
    msgs = state.get("messages") or []
    oq = _last_user_text(msgs).strip()
    if not oq:
        trace_event("rag_abort", reason="empty_user_text")
        return "Нет текста пользовательского запроса для поиска."

    sf = (search_focus or "").strip()
    use_mq = bool(state.get("use_multi_query", False))
    top_k = int(state.get("top_k", 8))

    trace_event(
        "rag_start",
        user_query_chars=len(oq),
        search_focus=sf[:400] if sf else None,
        search_focus_chars=len(sf),
        use_multi_query=use_mq,
        top_k=top_k,
    )

    catalog = truncate_catalog(load_catalog())
    roles = analyze_role_filters_only(oq, catalog["roles"])
    trace_event(
        "role_analyzer",
        role_allowlist=roles,
        catalog_role_count=len(catalog.get("roles") or []),
    )

    if use_mq:
        n = max(1, config.MULTI_QUERY_VARIANTS)
        queries = rephrase_queries_for_search(oq, n)
    else:
        queries = [oq]
    trace_event(
        "multi_query",
        enabled=use_mq,
        num_queries=len([q for q in queries if (q or "").strip()]),
        queries=queries,
    )

    pool_docs = retrieve_hybrid_pool(
        queries, faiss_store, bm25, roles
    )
    pool_meta = [
        {
            "chunk_id": d.metadata.get("chunk_id"),
            "vacancy_id": d.metadata.get("id"),
            "professional_role_name": (d.metadata.get("professional_role_name") or "")[:120],
        }
        for d in pool_docs[: config.RERANK_POOL]
    ]
    trace_event(
        "retrieve_pool",
        pool_size=len(pool_docs),
        chunk_ids=[m["chunk_id"] for m in pool_meta if m["chunk_id"] is not None],
        vacancy_ids_unique=len({m["vacancy_id"] for m in pool_meta if m.get("vacancy_id")}),
    )

    hits = rerank_pool(oq, pool_docs, reranker, top_k)
    rerank_meta = [
        {
            "chunk_id": d.metadata.get("chunk_id"),
            "vacancy_id": d.metadata.get("id"),
            "score": float(sc),
            "professional_role_name": (d.metadata.get("professional_role_name") or "")[:120],
        }
        for d, sc in hits
    ]
    trace_event("rerank", final_k=len(hits), hits=rerank_meta)

    docs = [d for d, _ in hits]
    if not docs:
        trace_event("rag_empty", after_rerank=True)
        return "По запросу ничего не найдено в индексе вакансий."
    trace_event(
        "rag_context_built",
        num_sources=len(docs),
        context_chars=len(format_context_for_llm(docs)),
    )
    return format_context_for_llm(docs)


class HRPipelineState(TypedDict, total=False):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    remaining_steps: RemainingSteps
    top_k: int
    use_multi_query: bool
    query: str


def _last_user_text(messages: Sequence[BaseMessage]) -> str:
    """Извлекает текст последнего сообщения пользователя из истории сообщений.

    Args:
        messages: последовательность сообщений LangChain.

    Returns:
        Текст последнего ``HumanMessage`` или пустая строка.
    """
    for m in reversed(list(messages)):
        if isinstance(m, HumanMessage):
            c = m.content
            return c if isinstance(c, str) else str(c)
    return ""


def build_hr_pipeline_graph(
        faiss_store: FAISSVectorStore,
        bm25: BM25Searcher,
        reranker: Reranker,
        *,
        hr_system_prompt: str | None = None,
) -> Any:
    """Строит LangGraph ReAct-агент для HR-ассистента.

    Создаёт инструмент ``search_vacancies_knowledge``, который вызывает
    ``run_rag_search_tool_body`` для поиска по базе вакансий. Агент сам
    решает, когда использовать инструмент, а когда ответить самостоятельно
    (например, на приветствия).

    Args:
        faiss_store: векторное хранилище FAISS.
        bm25: поисковик BM25.
        reranker: объект реранкера.
        hr_system_prompt: кастомный системный промпт для агента (опционально).

    Returns:
        Скомпилированный граф LangGraph.
    """
    from langchain_core.tools import tool

    sys_prompt = hr_system_prompt or (
        "Ты HR-ассистент по вакансиям. Отвечай на русском.\n"
        "Для вопросов о вакансиях, требованиях, зарплате в данных, ролях и похожим темам вызывай инструмент "
        "search_vacancies_knowledge (передавай в search_focus краткую суть поиска).\n"
        "На приветствия («Привет», «Здравствуй») и общие фразы без запроса к базе отвечай сам, без инструмента.\n"
        "После получения контекста из инструмента используй только эти факты; если данных мало — скажи об этом.\n"
        "В ответе делай ссылки на источник, из которого взята информация, но только если полностью уверен.\n"
        "В конце ответа по возможности укажи vacancy_id из контекста."
    )

    @tool
    def search_vacancies_knowledge(
            search_focus: str,
            state: Annotated[dict, InjectedState],
    ) -> str:
        """Поиск фрагментов описаний вакансий в индексе. Вызывай для вопросов к базе вакансий."""
        return run_rag_search_tool_body(
            state, faiss_store, bm25, reranker, search_focus=search_focus
        )

    model = get_chat_model()
    react_graph = create_react_agent(
        model,
        tools=[search_vacancies_knowledge],
        prompt=sys_prompt,
        state_schema=HRPipelineState,
    )

    graph = StateGraph(HRPipelineState)
    graph.add_node("chat", react_graph)
    graph.add_edge(START, "chat")
    graph.add_edge("chat", END)
    return graph.compile()


def build_rag_graph(
        faiss_store: FAISSVectorStore,
        bm25: BM25Searcher,
        reranker: Reranker,
        *,
        hr_system_prompt: str | None = None,
) -> Any:
    """Псевдоним для ``build_hr_pipeline_graph``.

    Args:
        faiss_store: векторное хранилище FAISS.
        bm25: поисковик BM25.
        reranker: объект реранкера.
        hr_system_prompt: кастомный системный промпт (опционально).

    Returns:
        Скомпилированный граф LangGraph.
    """
    return build_hr_pipeline_graph(
        faiss_store, bm25, reranker, hr_system_prompt=hr_system_prompt
    )


def load_search_stack() -> Tuple[FAISSVectorStore, BM25Searcher, Reranker]:
    """Загружает все компоненты поискового стека: FAISS, BM25 и реранкер.

    Инициализирует GigaChat Embeddings, загружает FAISS индекс из директории,
    BM25 индекс из pickle-файла и создаёт реранкер.

    Returns:
        Кортеж ``(faiss_store, bm25, reranker)``.

    Raises:
        RuntimeError: если FAISS или BM25 индексы не найдены.
    """
    embeddings = get_gigachat_embeddings()
    store = FAISSVectorStore(embeddings).load(str(config.FAISS_LANGCHAIN_DIR))
    bm25 = BM25Searcher(str(config.BM25_SEARCHER_PKL))
    bm25._ensure_loaded()
    reranker = Reranker()
    return store, bm25, reranker


def last_assistant_text(messages: Sequence[BaseMessage]) -> str:
    """Извлекает текст последнего ответа ассистента (без вызовов инструментов) из истории.

    Пропускает сообщения с ``tool_calls`` и возвращает первый непустой
    текст ``AIMessage``, не связанный с вызовом инструментов.

    Args:
        messages: последовательность сообщений LangChain.

    Returns:
        Текст ответа ассистента или пустая строка.
    """
    for m in reversed(list(messages)):
        if isinstance(m, AIMessage):
            if getattr(m, "tool_calls", None):
                continue
            c = m.content
            if isinstance(c, str) and c.strip():
                return c.strip()
            if isinstance(c, list):
                parts = []
                for block in c:
                    if isinstance(block, dict) and block.get("type") == "text":
                        parts.append(block.get("text", ""))
                if parts:
                    return "\n".join(parts).strip()
    return ""
