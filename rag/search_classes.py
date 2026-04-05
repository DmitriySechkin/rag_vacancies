import json
import pickle
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from rag import config

import nltk
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from rank_bm25 import BM25Okapi
from tqdm import tqdm

try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)

try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords", quiet=True)

try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)

import pymorphy3


class FAISSVectorStore:
    """векторное хранилище faiss с опциональной L2-нормализацией"""

    def __init__(
        self,
        embeddings: Embeddings,
        distance_strategy: DistanceStrategy = DistanceStrategy.MAX_INNER_PRODUCT,
        normalize_L2: bool = True,
    ) -> None:
        self.embeddings = embeddings
        self.distance_strategy = distance_strategy
        self.normalize_L2 = normalize_L2
        self._db: Optional[FAISS] = None

        if normalize_L2 and distance_strategy == DistanceStrategy.MAX_INNER_PRODUCT:
            warnings.filterwarnings(
                "ignore",
                message="Normalizing L2 is not applicable for metric type",
            )

    def from_documents(
        self,
        documents: List[Document],
        save_path: Optional[str] = None,
    ) -> "FAISSVectorStore":
        """Строит FAISS индекс из списка документов и сохраняет его.

        Args:
            documents: список документов для индексации.
            save_path: путь для сохранения индекса (опционально).

        Returns:
            Сам объект для цепочки вызовов.
        """
        self._db = FAISS.from_documents(
            documents,
            self.embeddings,
            distance_strategy=self.distance_strategy,
            normalize_L2=self.normalize_L2,
        )
        if save_path:
            self.save(save_path)
        return self

    def load(self, path: str) -> "FAISSVectorStore":
        """Загружает FAISS индекс из директории.

        Восстанавливает конфигурацию из ``config.json`` и загружает
        индекс через ``FAISS.load_local``.

        Args:
            path: путь к директории с индексом.

        Returns:
            Сам объект с загруженным индексом.
        """
        path_p = Path(path)
        config_path = path_p / "config.json"
        if config_path.exists():
            with open(config_path, encoding="utf-8") as f:
                cfg = json.load(f)
            self.distance_strategy = DistanceStrategy(
                cfg.get("distance_strategy", "MAX_INNER_PRODUCT")
            )
            self.normalize_L2 = cfg.get("normalize_L2", True)

        self._db = FAISS.load_local(
            str(path_p),
            self.embeddings,
            distance_strategy=self.distance_strategy,
            allow_dangerous_deserialization=True,
        )
        self._db._normalize_L2 = self.normalize_L2
        return self

    def save(self, path: str) -> None:
        """Сохраняет FAISS индекс и конфигурацию в указанную директорию.

        Args:
            path: путь для сохранения.

        Raises:
            RuntimeError: если индекс не инициализирован.
        """
        if self._db is None:
            raise RuntimeError("Index is not initialized")
        path_p = Path(path)
        path_p.mkdir(parents=True, exist_ok=True)
        cfg = {
            "distance_strategy": self.distance_strategy.value
            if hasattr(self.distance_strategy, "value")
            else str(self.distance_strategy),
            "normalize_L2": self.normalize_L2,
        }
        with open(path_p / "config.json", "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
        self._db.save_local(str(path_p))

    def search(
        self,
        query: str,
        k: int = 4,
        return_scores: bool = True,
        metadata_filter: Optional[Callable[[Dict[str, Any]], bool]] = None,
        fetch_k: Optional[int] = None,
    ) -> List[Tuple[Document, float]] | List[Document]:
        """Ищет ближайшие документы в FAISS по семантической схожести.

        При наличии ``metadata_filter`` сначала извлекается расширенный набор
        (``fetch_k``), затем фильтруется по метаданным и возвращаются top-k.

        Args:
            query: текст запроса для поиска.
            k: число возвращаемых результатов.
            return_scores: возвращать ли оценки схожести.
            metadata_filter: функция фильтрации по метаданным.
            fetch_k: сколько документов извлечь до фильтрации (авто если None).

        Returns:
            Список ``(Document, score)`` или ``[Document]`` если ``return_scores=False``.

        Raises:
            RuntimeError: если индекс не инициализирован.
        """
        if self._db is None:
            raise RuntimeError("Index is not initialized")

        fk: Optional[int] = None
        if metadata_filter is not None:
            ntotal = 1
            idx = getattr(self._db, "index", None)

            if idx is not None:
                ntotal = max(1, int(idx.ntotal))

            base_fetch = k * max(1, config.FAISS_FILTER_FETCH_MULT)
            fk = fetch_k if fetch_k is not None else min(ntotal, max(base_fetch, k * 5))
        kw: dict[str, Any] = {}

        if metadata_filter is not None:
            kw["filter"] = metadata_filter
            kw["fetch_k"] = fk

        if return_scores:
            return self._db.similarity_search_with_score(query, k=k, **kw)
        return self._db.similarity_search(query, k=k, **kw)

    def add_documents(self, documents: List[Document]) -> None:
        """Добавляет документы в существующий FAISS индекс.

        Args:
            documents: список документов для добавления.

        Raises:
            RuntimeError: если индекс не инициализирован.
        """
        if self._db is None:
            raise RuntimeError("Index is not initialized")
        self._db.add_documents(documents)

    def get_documents(self, ids: Optional[List[str]] = None) -> List[Document]:
        """Возвращает документы из FAISS хранилища по идентификаторам.

        Args:
            ids: список идентификаторов документов (все если None).

        Returns:
            Список объектов Document.

        Raises:
            RuntimeError: если индекс не инициализирован.
        """
        if self._db is None:
            raise RuntimeError("Index is not initialized")
        if ids is None:
            ids = list(self._db.index_to_docstore_id.values())
        documents: List[Document] = []
        for doc_id in ids:
            if doc_id in self._db.docstore._dict:
                documents.append(self._db.docstore._dict[doc_id])
        return documents

    def get_metadata(self, ids: Optional[List[str]] = None) -> List[dict]:
        """Возвращает метаданные документов из FAISS хранилища.

        Args:
            ids: список идентификаторов документов (все если None).

        Returns:
            Список словарей метаданных.
        """
        documents = self.get_documents(ids)
        return [doc.metadata for doc in documents]

    def get_all_ids(self) -> List[str]:
        """Возвращает все идентификаторы документов в FAISS индексе.

        Returns:
            Список идентификаторов документов.

        Raises:
            RuntimeError: если индекс не инициализирован.
        """
        if self._db is None:
            raise RuntimeError("Index is not initialized")
        return list(self._db.index_to_docstore_id.values())


class BM25Searcher:
    """лексический поиск BM25 с предобработкой текста"""

    def __init__(self, path: str, language: str = "russian") -> None:
        self.stop_words = set(nltk.corpus.stopwords.words(language))
        self.tokenizer = nltk.word_tokenize
        self.morph = pymorphy3.MorphAnalyzer()
        self._path = path
        self.bm25: BM25Okapi | None = None
        self.documents: List[dict[str, Any]] | None = None

    def preprocess(self, text: str) -> List[str]:
        """Предобрабатывает текст: токенизация, удаление стоп-слов и лемматизация.

        Args:
            текст: исходный текст для обработки.

        Returns:
            Список лемматизированных токенов.
        """
        tokens = self.tokenizer(text.lower())
        tokens = [t for t in tokens if t.isalpha() and t not in self.stop_words]
        return [self.morph.parse(t)[0].normal_form for t in tokens]

    def _ensure_loaded(self) -> None:
        if self.bm25 is None or self.documents is None:
            self._load(self._path)

    def build_index(self, chunks: List[Document]) -> "BM25Searcher":
        """Строит BM25 индекс из списка чанков документов.

        Для каждого чанка выполняется предобработка (токенизация, лемматизация),
        затем строится индекс BM25Okapi. Результат сохраняется в pickle-файл.

        Args:
            chunks: список чанков документов для индексации.

        Returns:
            Сам объект для цепочки вызовов.
        """
        all_chunks: List[dict[str, Any]] = []
        for item in tqdm(chunks, desc="Indexing documents"):
            processed = self.preprocess(item.page_content)
            meta = item.metadata or {}
            all_chunks.append(
                {
                    "tokens": processed,
                    "original": item.page_content,
                    "metadata": {
                        "id": meta.get("id"),
                        "chunk_id": meta.get("chunk_id"),
                        "title": meta.get("title", ""),
                        "professional_role_name": meta.get("professional_role_name", ""),
                        "professional_role_id": meta.get("professional_role_id", 0),
                    },
                }
            )
        tokenized_corpus = [c["tokens"] for c in all_chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)
        self.documents = all_chunks
        self._save_index(self._path)
        return self

    def _save_index(self, filename: str) -> None:
        """Сохраняет BM25 индекс и документы в pickle-файл.

        Args:
            filename: путь к файлу для сохранения.
        """
        with open(filename, "wb") as f:
            pickle.dump({"index": self.bm25, "documents": self.documents}, f)

    def _load(self, index_path: str) -> None:
        """Загружает BM25 индекс и документы из pickle-файла.

        Args:
            index_path: путь к pickle-файлу.
        """
        with open(index_path, "rb") as f:
            data = pickle.load(f)
        self.bm25 = data["index"]
        self.documents = data["documents"]

    def search(
        self,
        query: str,
        limit: int = 10,
        *,
        role_allowlist: Optional[List[str]] = None,
    ) -> List[dict[str, Any]]:
        """Ищет документы по BM25 с опциональной фильтрацией по профессиональным ролям.

        Выполняет предобработку запроса, вычисляет BM25-оценки для всех документов,
        сортирует по убыванию и возвращает top-``limit`` результатов.

        Args:
            query: текст поисого запроса.
            limit: максимальное число результатов.
            role_allowlist: фильтр по профессиональным ролям (None — без фильтра).

        Returns:
            Список словарей с полями ``text``, ``title``, ``score``, ``id``,
            ``chunk_id``, ``professional_role_name``, ``professional_role_id``.
        """
        self._ensure_loaded()
        assert self.bm25 is not None and self.documents is not None
        roles_f = frozenset(role_allowlist) if role_allowlist else None

        def meta_ok(md: dict[str, Any]) -> bool:
            r = (md.get("professional_role_name") or "").strip()
            if roles_f is not None and r not in roles_f:
                return False
            return True

        tokens = self.preprocess(query)
        scores = self.bm25.get_scores(tokens)
        sorted_indices = sorted(range(len(scores)), key=lambda i: -scores[i])
        out: List[dict[str, Any]] = []
        need_filter = roles_f is not None
        for i in sorted_indices:
            if scores[i] == 0:
                continue
            md = self.documents[i]["metadata"]
            if need_filter and not meta_ok(md):
                continue
            out.append(
                {
                    "text": self.documents[i]["original"],
                    "title": md.get("title", ""),
                    "score": float(scores[i]),
                    "id": md.get("id"),
                    "chunk_id": md.get("chunk_id"),
                    "professional_role_name": md.get("professional_role_name"),
                    "professional_role_id": md.get("professional_role_id", 0),
                }
            )
            if len(out) >= limit:
                break
        return out


class Reranker:
    """реранкер на основе HuggingFace"""

    def __init__(
        self,
        model_name: str = "amberoad/bert-multilingual-passage-reranking-msmarco",
    ) -> None:
        self.model = HuggingFaceCrossEncoder(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
        )

    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_k: int = 5,
    ) -> List[Tuple[Document, float]]:
        """Реранкинг документов через BERT кросс-энкодер.

        Формирует пары ``(query, doc_text)`` для каждого документа, получает
        оценки релевантности от модели и возвращает top-``top_k`` документов,
        отсортированных по убыванию scores.

        Args:
            query: исходный запрос пользователя.
            documents: список документов для реранкинга.
            top_k: число лучших документов после реранкинга.

        Returns:
            Список кортежей ``(Document, score)`` отсортированный по убыванию.
        """
        if not documents:
            return []
        pairs = [(query, doc.page_content) for doc in documents]
        model = self.model
        if hasattr(model, "score"):
            scores = model.score(pairs)
        else:
            scores = model.predict(pairs)
        ranked = [(doc, float(s)) for doc, s in zip(documents, scores)]
        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked[:top_k]
