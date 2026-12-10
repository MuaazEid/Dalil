"""High-level API:

    from dalil import Engine
    eng = Engine("my.db", embedder="hashing", backend="groq")
    eng.add_folder("./my_docs")
    print(eng.ask("What is the notice period?").answer)
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from .embed import get_embedder
from .generate import PRESETS, ChatClient, ExtractiveChat, OllamaChat, OpenAICompatChat
from .loaders import LoadError, detect_lang, find_files, load_file
from .pipeline import AnswerResult, RagEngine
from .retrieve import HybridRetriever
from .store import IngestStats, Store
from .text import chunk_text


@dataclass(frozen=True)
class FileResult:
    path: Path
    stats: IngestStats | None
    error: str = ""


def make_chat(backend: str = "ollama", model: str = "", *, api_base: str = "",
              api_key_env: str = "", ollama_url: str = "http://localhost:11434") -> ChatClient:
    if backend == "extractive":
        return ExtractiveChat()
    if backend == "ollama":
        return OllamaChat(model=model or "qwen2.5:7b", base_url=ollama_url)
    base, key_env, default_model = PRESETS.get(backend, ("", "", ""))
    base = api_base or base
    if not base:
        raise ValueError("api_base is required for backend 'openai'")
    env = api_key_env or key_env
    key = os.environ.get(env, "") if env else ""
    if key_env and not key:
        raise ValueError(f"set the {env} environment variable to use backend '{backend}'")
    model = model or default_model
    if not model:
        raise ValueError("a model name is required for this backend (--model)")
    return OpenAICompatChat(model=model, base_url=base, api_key=key)


class Engine:
    def __init__(self, db: str | Path = "dalil.db", *, embedder: str = "ollama",
                 embed_model: str = "bge-m3", backend: str = "ollama", model: str = "",
                 api_base: str = "", api_key_env: str = "",
                 ollama_url: str = "http://localhost:11434", chat: ChatClient | None = None,
                 support_threshold: float = 0.6, dense_min_score: float | None = None):
        self.store = Store(Path(db))
        self.embedder = get_embedder(embedder, model=embed_model, base_url=ollama_url)
        self._chat = chat
        self._chat_args = dict(backend=backend, model=model, api_base=api_base,
                               api_key_env=api_key_env, ollama_url=ollama_url)
        self.support_threshold = support_threshold
        self.dense_min_score = dense_min_score

    def close(self) -> None:
        self.store.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def chat(self) -> ChatClient:
        if self._chat is None:
            self._chat = make_chat(**self._chat_args)
        return self._chat

    def add_text(self, doc_id: str, text: str, *, title: str = "", lang: str = "",
                 source_url: str = "", max_chars: int = 900, force: bool = False) -> IngestStats:
        return self.store.ingest(
            doc_id=doc_id, title=title or doc_id, lang=lang or detect_lang(text), text=text,
            chunks=chunk_text(text, max_chars=max_chars), embedder=self.embedder,
            source_url=source_url, force=force)

    def add_file(self, path: str | Path, *, root: str | Path | None = None, **kw) -> IngestStats:
        p = Path(path)
        rel = p.relative_to(root) if root else Path(p.name)
        doc_id = re.sub(r"[^\w.\-]+", "-", rel.as_posix()).strip("-").lower()
        return self.add_text(doc_id, load_file(p), title=p.stem, source_url=str(rel), **kw)

    def add_folder(self, folder: str | Path, **kw) -> list[FileResult]:
        results = []
        for p in find_files(folder):
            try:
                results.append(FileResult(p, self.add_file(p, root=folder, **kw)))
            except LoadError as exc:
                results.append(FileResult(p, None, str(exc)))
        return results

    def retriever(self) -> HybridRetriever:
        return HybridRetriever(self.store, self.embedder)

    def search(self, query: str, *, top_k: int = 5, lang: str | None = None,
               mode: str = "hybrid"):
        return self.retriever().search(query, top_k=top_k, lang=lang, mode=mode)

    def ask(self, question: str, *, top_k: int = 5, lang: str | None = None,
            mode: str = "hybrid") -> AnswerResult:
        rag = RagEngine(self.retriever(), self.chat,
                        support_threshold=self.support_threshold,
                        dense_min_score=self.dense_min_score)
        return rag.ask(question, top_k=top_k, lang=lang, mode=mode)

    def stats(self) -> dict:
        return self.store.stats()
