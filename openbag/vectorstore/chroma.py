"""ChromaDB vector store integration."""

from __future__ import annotations

import os
import re
from pathlib import Path

import chromadb
from pydantic import BaseModel

from openbag.config import get_settings
from openbag.repository.chunker import CodeChunk


class StoredMatch(BaseModel):
    """A retrieved code/documentation chunk with similarity distance."""

    chunk_id: str
    content: str
    file_path: str
    language: str
    start_line: int
    end_line: int
    symbol_name: str | None = None
    symbol_kind: str | None = None
    distance: float = 0.0


def sanitize_collection_name(name: str) -> str:
    """Normalize a repository name into a valid ChromaDB collection name."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_-")
    if not cleaned:
        cleaned = "default"
    prefixed = f"openbag_{cleaned}"
    return prefixed[:63]


class ChromaVectorStore:
    """Persistent or ephemeral ChromaDB vector store wrapper."""

    def __init__(self, persist_dir: Path | None = None, ephemeral: bool = False) -> None:
        if ephemeral:
            self._client = chromadb.EphemeralClient()
            self.persist_dir = None
        else:
            target_dir = (persist_dir or get_settings().vector_db_dir).resolve()
            target_dir.mkdir(parents=True, exist_ok=True)
            if os.name == "posix":
                os.chmod(target_dir, 0o700)
            self._client = chromadb.PersistentClient(path=str(target_dir))
            self.persist_dir = target_dir

    def _get_collection(self, collection_name: str):
        return self._client.get_or_create_collection(
            name=sanitize_collection_name(collection_name),
            metadata={"hnsw:space": "cosine"},
        )

    def reset_collection(self, collection_name: str) -> None:
        """Delete an existing collection if present."""
        safe_name = sanitize_collection_name(collection_name)
        existing = [col.name for col in self._client.list_collections()]
        if safe_name in existing:
            self._client.delete_collection(name=safe_name)

    def upsert_chunks(
        self,
        collection_name: str,
        chunks: list[CodeChunk],
        embeddings: list[list[float]],
    ) -> int:
        """Store or update code chunks and their embeddings in ChromaDB."""
        if not chunks:
            return 0
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings must have the same length.")

        collection = self._get_collection(collection_name)
        ids = [chunk.chunk_id for chunk in chunks]
        documents = [chunk.content for chunk in chunks]
        metadatas = [
            {
                "file_path": chunk.file_path,
                "language": chunk.language,
                "start_line": chunk.start_line,
                "end_line": chunk.end_line,
                "symbol_name": chunk.symbol_name or "",
                "symbol_kind": chunk.symbol_kind or "",
            }
            for chunk in chunks
        ]

        collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(chunks)

    def count(self, collection_name: str) -> int:
        """Return the number of indexed chunks in a collection."""
        safe_name = sanitize_collection_name(collection_name)
        existing = [col.name for col in self._client.list_collections()]
        if safe_name not in existing:
            return 0
        return self._client.get_collection(name=safe_name).count()

    def query(
        self,
        collection_name: str,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[StoredMatch]:
        """Run semantic similarity search against an indexed collection."""
        total = self.count(collection_name)
        if total == 0:
            return []

        collection = self._get_collection(collection_name)
        result = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, total),
            include=["documents", "metadatas", "distances"],
        )

        ids = result.get("ids", [[]])[0]
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        matches: list[StoredMatch] = []
        for chunk_id, doc, meta, dist in zip(ids, docs, metas, distances, strict=True):
            matches.append(
                StoredMatch(
                    chunk_id=chunk_id,
                    content=doc,
                    file_path=str(meta.get("file_path", "")),
                    language=str(meta.get("language", "unknown")),
                    start_line=int(meta.get("start_line", 1)),
                    end_line=int(meta.get("end_line", 1)),
                    symbol_name=meta.get("symbol_name") or None,
                    symbol_kind=meta.get("symbol_kind") or None,
                    distance=float(dist),
                )
            )
        return matches
