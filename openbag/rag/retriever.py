"""Semantic retrieval with metadata-aware reranking and deduplication."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from openbag.config import get_settings
from openbag.embeddings.generator import EmbeddingProvider, get_embedding_generator
from openbag.repository.chunker import CodeChunk
from openbag.vectorstore.chroma import ChromaVectorStore, StoredMatch

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_.\-/]{2,}")
_DEFAULT_MAX_DISTANCE = 1.25


def _extract_query_tokens(query: str) -> set[str]:
    """Extract normalized identifier and filename tokens from a query."""
    tokens: set[str] = set()
    for raw in _TOKEN_RE.findall(query.lower()):
        cleaned = raw.strip(".,:;!?()[]{}\"'`")
        if len(cleaned) >= 2:
            tokens.add(cleaned)
            if "/" in cleaned:
                tokens.add(Path(cleaned).name)
    return tokens


def _overlap_ratio(a_start: int, a_end: int, b_start: int, b_end: int) -> float:
    """Compute line-range overlap ratio relative to the shorter span."""
    overlap = max(0, min(a_end, b_end) - max(a_start, b_start) + 1)
    if overlap == 0:
        return 0.0
    len_a = max(1, a_end - a_start + 1)
    len_b = max(1, b_end - b_start + 1)
    return overlap / min(len_a, len_b)


class RepositoryRetriever:
    """Indexes code chunks and retrieves relevant context for natural-language queries."""

    def __init__(
        self,
        embedder: EmbeddingProvider | None = None,
        vector_store: ChromaVectorStore | None = None,
    ) -> None:
        self.embedder = embedder or get_embedding_generator()
        self.vector_store = vector_store or ChromaVectorStore()

    def index_size(self, repo_name: str) -> int:
        """Return the number of indexed chunks for `repo_name`."""
        return self.vector_store.count(repo_name)

    def index_chunks(
        self,
        repo_name: str,
        chunks: list[CodeChunk],
        reset: bool = True,
    ) -> int:
        """Embed and store repository chunks in the vector store."""
        if reset:
            self.vector_store.reset_collection(repo_name)
        if not chunks:
            return 0
        texts = [chunk.content for chunk in chunks]
        embeddings = self.embedder.embed_texts(texts)
        return self.vector_store.upsert_chunks(repo_name, chunks, embeddings)

    @staticmethod
    def _score_candidate(match: StoredMatch, query_tokens: set[str]) -> tuple[float, bool]:
        """Compute adjusted relevance score (lower is better) and whether metadata matched."""
        score = match.distance
        has_lexical_hit = False

        if match.symbol_name:
            sym_lower = match.symbol_name.lower()
            if sym_lower in query_tokens:
                score -= 0.25
                has_lexical_hit = True
            elif any(tok in sym_lower for tok in query_tokens if len(tok) >= 3):
                score -= 0.10
                has_lexical_hit = True

        file_path_lower = match.file_path.lower()
        file_name_lower = Path(file_path_lower).name
        file_stem_lower = Path(file_path_lower).stem
        if file_path_lower in query_tokens or file_name_lower in query_tokens:
            score -= 0.22
            has_lexical_hit = True
        elif file_stem_lower in query_tokens and len(file_stem_lower) >= 3:
            score -= 0.12
            has_lexical_hit = True

        if match.language != "unknown" and match.language.lower() in query_tokens:
            score -= 0.05
            has_lexical_hit = True

        content_lower = match.content.lower()
        if any(tok in content_lower for tok in query_tokens if len(tok) >= 4):
            score -= 0.04
            has_lexical_hit = True

        return score, has_lexical_hit

    def retrieve(
        self,
        repo_name: str,
        query: str,
        top_k: int | None = None,
        max_distance: float | None = _DEFAULT_MAX_DISTANCE,
    ) -> list[StoredMatch]:
        """Retrieve, rerank, and deduplicate the most relevant chunks for a query."""
        total = self.vector_store.count(repo_name)
        if total == 0:
            return []

        limit = top_k or get_settings().retrieval_top_k
        candidate_k = min(total, max(limit * 3, limit + 5))
        query_vec = self.embedder.embed_query(query)
        candidates = self.vector_store.query(repo_name, query_vec, top_k=candidate_k)
        if not candidates:
            return []

        query_tokens = _extract_query_tokens(query)
        scored: list[tuple[float, bool, StoredMatch]] = []
        for candidate in candidates:
            adj_score, lexical_hit = self._score_candidate(candidate, query_tokens)
            if max_distance is not None and candidate.distance > max_distance and not lexical_hit:
                continue
            scored.append((adj_score, lexical_hit, candidate))

        scored.sort(key=lambda item: (item[0], item[2].distance))

        selected: list[StoredMatch] = []
        file_counts: Counter[str] = Counter()
        max_per_file = 2 if limit >= 3 else limit

        for _, _, candidate in scored:
            if any(
                existing.file_path == candidate.file_path
                and _overlap_ratio(
                    existing.start_line,
                    existing.end_line,
                    candidate.start_line,
                    candidate.end_line,
                )
                >= 0.5
                for existing in selected
            ):
                continue

            if file_counts[candidate.file_path] >= max_per_file:
                continue

            selected.append(candidate)
            file_counts[candidate.file_path] += 1
            if len(selected) >= limit:
                break

        # If file-diversity cap left fewer than `limit`, allow remaining non-overlapping chunks
        if len(selected) < limit:
            selected_ids = {item.chunk_id for item in selected}
            for _, _, candidate in scored:
                if candidate.chunk_id in selected_ids:
                    continue
                if any(
                    existing.file_path == candidate.file_path
                    and _overlap_ratio(
                        existing.start_line,
                        existing.end_line,
                        candidate.start_line,
                        candidate.end_line,
                    )
                    >= 0.5
                    for existing in selected
                ):
                    continue
                selected.append(candidate)
                if len(selected) >= limit:
                    break

        return selected
