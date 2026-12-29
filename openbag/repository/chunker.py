"""Code-aware and line-aware chunking for repository files."""

from __future__ import annotations

from pydantic import BaseModel

from openbag.repository.loader import LoadedFile
from openbag.repository.parser import ParsedFile, parse_file


class CodeChunk(BaseModel):
    """A self-contained text/code chunk with preserved source metadata."""

    chunk_id: str
    file_path: str
    language: str
    content: str
    start_line: int
    end_line: int
    symbol_name: str | None = None
    symbol_kind: str | None = None


def _split_lines_with_overlap(
    lines: list[str],
    base_line: int,
    max_chunk_chars: int,
    overlap_lines: int,
) -> list[tuple[int, int, str]]:
    """Split a block of lines into bounded chunks with line overlap."""
    if not lines:
        return []

    chunks: list[tuple[int, int, str]] = []
    start_idx = 0
    total = len(lines)

    while start_idx < total:
        char_count = 0
        end_idx = start_idx

        while end_idx < total:
            line_len = len(lines[end_idx]) + 1
            if end_idx > start_idx and char_count + line_len > max_chunk_chars:
                break
            char_count += line_len
            end_idx += 1

        chunk_text = "\n".join(lines[start_idx:end_idx])
        chunks.append((base_line + start_idx, base_line + end_idx - 1, chunk_text))

        if end_idx >= total:
            break

        next_start = max(start_idx + 1, end_idx - overlap_lines)
        start_idx = next_start

    return chunks


def chunk_parsed_file(
    parsed: ParsedFile,
    max_chunk_chars: int = 1500,
    overlap_lines: int = 5,
) -> list[CodeChunk]:
    """Chunk a parsed file, aligning to symbols when available."""
    chunks: list[CodeChunk] = []

    if parsed.symbols:
        for symbol in parsed.symbols:
            symbol_lines = symbol.content.splitlines()
            if len(symbol.content) <= max_chunk_chars:
                chunks.append(
                    CodeChunk(
                        chunk_id=f"{parsed.path}:{symbol.start_line}-{symbol.end_line}:{len(chunks)}",
                        file_path=parsed.path,
                        language=parsed.language,
                        content=symbol.content,
                        start_line=symbol.start_line,
                        end_line=symbol.end_line,
                        symbol_name=symbol.name,
                        symbol_kind=symbol.kind,
                    )
                )
            else:
                parts = _split_lines_with_overlap(
                    symbol_lines,
                    base_line=symbol.start_line,
                    max_chunk_chars=max_chunk_chars,
                    overlap_lines=overlap_lines,
                )
                for start_line, end_line, text in parts:
                    chunks.append(
                        CodeChunk(
                            chunk_id=f"{parsed.path}:{start_line}-{end_line}:{len(chunks)}",
                            file_path=parsed.path,
                            language=parsed.language,
                            content=text,
                            start_line=start_line,
                            end_line=end_line,
                            symbol_name=symbol.name,
                            symbol_kind=symbol.kind,
                        )
                    )
        return chunks

    all_lines = parsed.content.splitlines()
    for start_line, end_line, text in _split_lines_with_overlap(
        all_lines,
        base_line=1,
        max_chunk_chars=max_chunk_chars,
        overlap_lines=overlap_lines,
    ):
        chunks.append(
            CodeChunk(
                chunk_id=f"{parsed.path}:{start_line}-{end_line}:{len(chunks)}",
                file_path=parsed.path,
                language=parsed.language,
                content=text,
                start_line=start_line,
                end_line=end_line,
            )
        )

    return chunks


def chunk_repository(
    files: list[LoadedFile],
    max_chunk_chars: int = 1500,
    overlap_lines: int = 5,
) -> list[CodeChunk]:
    """Parse and chunk all loaded files in a repository."""
    all_chunks: list[CodeChunk] = []
    for loaded_file in files:
        parsed = parse_file(loaded_file)
        all_chunks.extend(
            chunk_parsed_file(
                parsed,
                max_chunk_chars=max_chunk_chars,
                overlap_lines=overlap_lines,
            )
        )
    return all_chunks
