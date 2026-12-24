"""Dual-document RAG indexer and retriever (ChromaDB primary + SQLite/NumPy safe fallback).

Indexes line-level chunks from both the resume and the job description, keyed
cleanly by run_id so concurrent or sequential runs never leak data across users.

Vector backends:
- ChromaDB (`PersistentClient` / `EphemeralClient`): primary engine used whenever
  the native runtime dependencies are available (Docker, Linux, macOS, and Windows
  hosts with Microsoft Visual C++ 2015-2022 Redistributable x64 installed).
- SQLite + NumPy cosine vector store: automatic, transparent fallback used ONLY
  if the host lacks `vcruntime140_1.dll` / `msvcp140_1.dll` on Windows (which
  causes native `chromadb`/`hnswlib`/`onnxruntime` DLL crashes) or when
  `VECTOR_BACKEND=sqlite_numpy` is explicitly requested.

Embedding backends (via EMBEDDING_BACKEND in .env):
- local_hash (default): zero-download, deterministic, offline L2-normalized
  feature-hashing embedding combining word tokens + character n-grams.
- chroma_default: ChromaDB's built-in ONNXMiniLM_L6_V2 dense embeddings.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any

import numpy as np

from app.config import get_settings
from app.schemas import ResumeLine

_WORD_RE = re.compile(r"[a-z0-9][a-z0-9+#.\-/]*", re.IGNORECASE)
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
    "is", "it", "of", "on", "or", "that", "the", "to", "with", "using", "via",
}
_SQLITE_LOCK = threading.Lock()


class LocalHashEmbeddingFunction:
    """Offline, zero-download deterministic embedding function.

    Combines weighted word tokens and character 3-4 grams via signed feature
    hashing (Weinberger et al.), producing unit-normalized 384-dim vectors so
    cosine similarity reflects both exact and morphological similarity
    (e.g., postgres <-> postgresql, react <-> reactjs).
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    @staticmethod
    def name() -> str:
        return "axiomforge_local_hash_v1"

    def _hash_feature(self, feat: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        idx = val % self.dim
        sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
        return idx, sign

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        lowered = text.lower()
        tokens = [t for t in _WORD_RE.findall(lowered) if t not in _STOPWORDS]
        for tok in tokens:
            idx, sign = self._hash_feature(f"w:{tok}")
            vec[idx] += sign * 2.0
            padded = f"<{tok}>"
            for n in (3, 4):
                if len(padded) >= n:
                    for i in range(len(padded) - n + 1):
                        ng = padded[i : i + n]
                        n_idx, n_sign = self._hash_feature(f"c{n}:{ng}")
                        vec[n_idx] += n_sign * 0.45
        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 0:
            vec = [x / norm for x in vec]
        return vec

    def __call__(self, input: list[str]) -> list[list[float]]:
        return [self._embed_one(doc) for doc in input]


def detect_vector_backend_capability() -> tuple[str, str]:
    """Check whether native ChromaDB runtime DLLs are available on this host.

    Returns (backend_name, reason).
    """
    forced = os.getenv("VECTOR_BACKEND", "").strip().lower()
    if forced == "sqlite_numpy":
        return "sqlite_numpy", "explicitly configured via VECTOR_BACKEND=sqlite_numpy"

    if platform.system() == "Windows":
        sys32 = Path(os.environ.get("WINDIR", r"C:\Windows")) / "System32"
        missing = [
            dll for dll in ("vcruntime140_1.dll", "msvcp140_1.dll")
            if not (sys32 / dll).exists()
        ]
        if missing:
            return (
                "sqlite_numpy",
                f"Windows missing {', '.join(missing)} (install VC++ 2015-2022 Redistributable x64 to enable native ChromaDB/hnswlib)",
            )
    return "chromadb", "native ChromaDB runtime available"


def _cosine_search(
    query_vec: list[float],
    docs: list[dict[str, Any]],
    top_k: int,
) -> list[dict[str, Any]]:
    if not docs:
        return []
    q = np.asarray(query_vec, dtype=np.float32)
    q_norm = float(np.linalg.norm(q))
    if q_norm == 0.0:
        return []
    q = q / q_norm

    mat = np.asarray([d["embedding"] for d in docs], dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1)
    norms = np.where(norms == 0.0, 1.0, norms)
    sims = (mat @ q) / norms

    order = np.argsort(-sims)[:top_k]
    hits: list[dict[str, Any]] = []
    for idx in order:
        sim = max(0.0, min(1.0, float(sims[idx])))
        d = docs[int(idx)]
        hits.append(
            {
                "line_number": int(d["line_number"]),
                "text": str(d["text"]),
                "similarity": round(sim, 4),
            }
        )
    return hits


class CareerRAGStore:
    """Dual-document (resume + JD) vector store with ChromaDB primary engine."""

    def __init__(
        self,
        persist_dir: str | None = None,
        embedding_backend: str | None = None,
        in_memory: bool = False,
    ) -> None:
        settings = get_settings()
        self.persist_dir = persist_dir or settings.chroma_persist_dir
        self.embedding_backend = embedding_backend or settings.embedding_backend
        self.in_memory = in_memory

        self.backend_name, self.backend_reason = detect_vector_backend_capability()
        self.local_embedder = LocalHashEmbeddingFunction(dim=384)
        self.chroma_client: Any = None
        self.chroma_ef: Any = None
        self._mem_store: dict[str, list[dict[str, Any]]] = {}
        self._sqlite_path: Path | None = None

        if self.backend_name == "chromadb":
            import chromadb
            from chromadb.config import Settings as ChromaSettings

            os.environ["ANONYMIZED_TELEMETRY"] = "False"
            chroma_cfg = ChromaSettings(anonymized_telemetry=False)
            if in_memory:
                self.chroma_client = chromadb.EphemeralClient(settings=chroma_cfg)
            else:
                Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
                self.chroma_client = chromadb.PersistentClient(
                    path=self.persist_dir,
                    settings=chroma_cfg,
                )
            if self.embedding_backend == "chroma_default":
                from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

                self.chroma_ef = DefaultEmbeddingFunction()
            else:
                self.chroma_ef = self.local_embedder
        else:
            # Safe pure-Python/SQLite/NumPy persistent vector backend
            if not in_memory:
                Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
                self._sqlite_path = Path(self.persist_dir) / "rag_vectors.sqlite3"
                self._init_sqlite()

    def _init_sqlite(self) -> None:
        if self._sqlite_path is None:
            return
        with _SQLITE_LOCK, sqlite3.connect(self._sqlite_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rag_chunks (
                    collection TEXT NOT NULL,
                    chunk_id TEXT NOT NULL,
                    doc_type TEXT NOT NULL,
                    line_number INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    PRIMARY KEY (collection, chunk_id)
                )
                """
            )
            conn.commit()

    @staticmethod
    def _collection_name(run_id: str) -> str:
        safe = re.sub(r"[^a-zA-Z0-9_-]", "", run_id)[:40] or "default"
        col = f"af_{safe}"
        return col if len(col) >= 3 else f"{col}_run"

    def index_documents(
        self,
        run_id: str,
        resume_lines: list[ResumeLine],
        job_lines: list[str],
    ) -> str:
        """Index resume and JD lines into a run-scoped vector collection."""
        col_name = self._collection_name(run_id)
        records: list[dict[str, Any]] = []

        for rline in resume_lines:
            text = rline.text.strip()
            if not text:
                continue
            records.append(
                {
                    "id": f"res_{rline.line_number}",
                    "doc_type": "resume",
                    "line_number": int(rline.line_number),
                    "text": text,
                }
            )
        for j_idx, raw_jline in enumerate(job_lines, start=1):
            text = raw_jline.strip()
            if not text:
                continue
            records.append(
                {
                    "id": f"job_{j_idx}",
                    "doc_type": "job",
                    "line_number": int(j_idx),
                    "text": text,
                }
            )

        if self.backend_name == "chromadb" and self.chroma_client is not None:
            try:
                self.chroma_client.delete_collection(col_name)
            except Exception:
                pass
            collection = self.chroma_client.get_or_create_collection(
                name=col_name,
                embedding_function=self.chroma_ef,
                metadata={"hnsw:space": "cosine"},
            )
            if records:
                collection.upsert(
                    ids=[r["id"] for r in records],
                    documents=[r["text"] for r in records],
                    metadatas=[
                        {"doc_type": r["doc_type"], "line_number": r["line_number"]}
                        for r in records
                    ],
                )
            return col_name

        # SQLite / in-memory fallback using identical cosine embeddings
        embeddings = self.local_embedder([r["text"] for r in records]) if records else []
        for rec, emb in zip(records, embeddings):
            rec["embedding"] = emb

        if self.in_memory or self._sqlite_path is None:
            self._mem_store[col_name] = records
        else:
            with _SQLITE_LOCK, sqlite3.connect(self._sqlite_path) as conn:
                conn.execute("DELETE FROM rag_chunks WHERE collection = ?", (col_name,))
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO rag_chunks
                    (collection, chunk_id, doc_type, line_number, text, embedding_json)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            col_name,
                            r["id"],
                            r["doc_type"],
                            r["line_number"],
                            r["text"],
                            json.dumps(r["embedding"]),
                        )
                        for r in records
                    ],
                )
                conn.commit()
        return col_name

    def _query_by_type(
        self,
        run_id: str,
        doc_type: str,
        query_text: str,
        top_k: int,
    ) -> list[dict[str, Any]]:
        col_name = self._collection_name(run_id)

        if self.backend_name == "chromadb" and self.chroma_client is not None:
            collection = self.chroma_client.get_collection(
                name=col_name,
                embedding_function=self.chroma_ef,
            )
            existing = collection.get(where={"doc_type": doc_type})
            available = len(existing.get("ids", []))
            if available == 0:
                return []
            res = collection.query(
                query_texts=[query_text],
                n_results=min(top_k, available),
                where={"doc_type": doc_type},
                include=["documents", "metadatas", "distances"],
            )
            hits: list[dict[str, Any]] = []
            for doc, meta, dist in zip(
                (res.get("documents") or [[]])[0],
                (res.get("metadatas") or [[]])[0],
                (res.get("distances") or [[]])[0],
            ):
                sim = max(0.0, min(1.0, 1.0 - float(dist)))
                hits.append(
                    {
                        "line_number": int(meta["line_number"]),
                        "text": str(doc),
                        "similarity": round(sim, 4),
                    }
                )
            return hits

        # SQLite / in-memory cosine retrieval
        if self.in_memory or self._sqlite_path is None:
            docs = [r for r in self._mem_store.get(col_name, []) if r["doc_type"] == doc_type]
        else:
            with _SQLITE_LOCK, sqlite3.connect(self._sqlite_path) as conn:
                rows = conn.execute(
                    """
                    SELECT line_number, text, embedding_json
                    FROM rag_chunks
                    WHERE collection = ? AND doc_type = ?
                    """,
                    (col_name, doc_type),
                ).fetchall()
            docs = [
                {
                    "line_number": int(line_no),
                    "text": str(text),
                    "embedding": json.loads(emb_json),
                }
                for line_no, text, emb_json in rows
            ]

        q_vec = self.local_embedder([query_text])[0]
        return _cosine_search(q_vec, docs, top_k=top_k)

    def query_resume(self, run_id: str, query_text: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Retrieve top-k resume lines matching the query using cosine similarity."""
        return self._query_by_type(run_id, "resume", query_text, top_k)

    def query_job(self, run_id: str, query_text: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Retrieve top-k job description lines matching a query."""
        return self._query_by_type(run_id, "job", query_text, top_k)

    def delete_run_collection(self, run_id: str) -> None:
        """Delete a run-scoped collection when cleaning up ephemeral/eval runs."""
        col_name = self._collection_name(run_id)
        if self.backend_name == "chromadb" and self.chroma_client is not None:
            try:
                self.chroma_client.delete_collection(col_name)
            except Exception:
                pass
            return
        self._mem_store.pop(col_name, None)
        if self._sqlite_path is not None and self._sqlite_path.exists():
            with _SQLITE_LOCK, sqlite3.connect(self._sqlite_path) as conn:
                conn.execute("DELETE FROM rag_chunks WHERE collection = ?", (col_name,))
                conn.commit()
