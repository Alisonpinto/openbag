"""Deterministic extraction and validation of repository file/line citations."""

from __future__ import annotations

import re

from pydantic import BaseModel

from openbag.vectorstore.chroma import StoredMatch

# Match file paths with extensions and line numbers, e.g. `src/auth.py:42-68` or `app.py:10`
_CITATION_RE = re.compile(
    r"(?<![A-Za-z0-9_/:])([A-Za-z0-9_.\-/]+?\.[A-Za-z0-9]{1,10}):(\d+)(?:-(\d+))?"
)


class Citation(BaseModel):
    """A source file and line-range reference."""

    file_path: str
    start_line: int
    end_line: int | None = None
    symbol_name: str | None = None
    symbol_kind: str | None = None
    verified: bool = True

    def format_location(self) -> str:
        """Format as `path:start-end` or `path:line`."""
        if self.end_line is not None:
            return f"{self.file_path}:{self.start_line}-{self.end_line}"
        return f"{self.file_path}:{self.start_line}"


def build_verified_citations(matches: list[StoredMatch]) -> list[Citation]:
    """Build deduplicated, verified citations directly from retrieved vector matches."""
    seen: set[tuple[str, int, int, str | None]] = set()
    citations: list[Citation] = []
    for match in matches:
        key = (match.file_path, match.start_line, match.end_line, match.symbol_name)
        if key in seen:
            continue
        seen.add(key)
        citations.append(
            Citation(
                file_path=match.file_path,
                start_line=match.start_line,
                end_line=match.end_line,
                symbol_name=match.symbol_name,
                symbol_kind=match.symbol_kind,
                verified=True,
            )
        )
    return citations


def extract_citations_from_text(text: str) -> list[Citation]:
    """Extract `path:line` and `path:start-end` citations from generated text."""
    seen: set[tuple[str, int, int | None]] = set()
    extracted: list[Citation] = []
    for match in _CITATION_RE.finditer(text):
        file_path = match.group(1).lstrip("./")
        start_line = int(match.group(2))
        end_line = int(match.group(3)) if match.group(3) else None
        key = (file_path, start_line, end_line)
        if key in seen:
            continue
        seen.add(key)
        extracted.append(
            Citation(
                file_path=file_path,
                start_line=start_line,
                end_line=end_line,
                verified=False,
            )
        )
    return extracted


def is_citation_supported(citation: Citation, matches: list[StoredMatch]) -> bool:
    """Verify whether a citation's file path and line range match retrieved chunks."""
    c_start = citation.start_line
    c_end = citation.end_line if citation.end_line is not None else citation.start_line

    for match in matches:
        if match.file_path != citation.file_path:
            continue
        # Line range overlaps with retrieved chunk (with 2-line boundary tolerance)
        if c_start <= match.end_line + 2 and c_end >= max(1, match.start_line - 2):
            return True
    return False


def validate_answer_citations(
    answer_text: str,
    matches: list[StoredMatch],
) -> tuple[str, list[Citation], list[Citation]]:
    """Validate citations in an LLM answer against retrieved `StoredMatch` metadata.

    Unsupported citations are flagged in-place and excluded from verified citations.
    """
    extracted = extract_citations_from_text(answer_text)
    verified: list[Citation] = []
    unsupported: list[Citation] = []

    for cit in extracted:
        if is_citation_supported(cit, matches):
            verified.append(cit.model_copy(update={"verified": True}))
        else:
            unsupported.append(cit.model_copy(update={"verified": False}))

    if not unsupported:
        return answer_text, verified, unsupported

    unsupported_locs = {cit.format_location() for cit in unsupported}

    def _flag_unsupported(match: re.Match[str]) -> str:
        raw = match.group(0)
        file_path = match.group(1).lstrip("./")
        start_line = int(match.group(2))
        end_line = int(match.group(3)) if match.group(3) else None
        loc = f"{file_path}:{start_line}-{end_line}" if end_line else f"{file_path}:{start_line}"
        if loc in unsupported_locs:
            return f"{raw} [unverified]"
        return raw

    sanitized = _CITATION_RE.sub(_flag_unsupported, answer_text)
    return sanitized, verified, unsupported
