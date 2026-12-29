"""Source-code and document structure parsing using Tree-sitter."""

from __future__ import annotations

import re

import tree_sitter_python
from pydantic import BaseModel, Field
from tree_sitter import Language, Node, Parser

from openbag.repository.loader import LoadedFile

_PYTHON_LANGUAGE = Language(tree_sitter_python.language())
_MARKDOWN_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


class CodeSymbol(BaseModel):
    """A structural unit (function, class, or markdown section) in a file."""

    name: str
    kind: str
    start_line: int
    end_line: int
    content: str


class ParsedFile(BaseModel):
    """Parsed representation of a repository file."""

    path: str
    language: str
    line_count: int
    content: str
    symbols: list[CodeSymbol] = Field(default_factory=list)


def _extract_identifier(node: Node, source_bytes: bytes) -> str:
    """Extract the identifier name from a Tree-sitter definition node."""
    name_node = node.child_by_field_name("name")
    if name_node is not None:
        return source_bytes[name_node.start_byte : name_node.end_byte].decode(
            "utf-8", errors="ignore"
        )
    return "<anonymous>"


def _parse_python(content: str) -> list[CodeSymbol]:
    """Extract top-level Python functions and classes via Tree-sitter."""
    parser = Parser(_PYTHON_LANGUAGE)
    source_bytes = content.encode("utf-8")
    tree = parser.parse(source_bytes)
    lines = content.splitlines()
    symbols: list[CodeSymbol] = []

    for child in tree.root_node.children:
        target = child
        if child.type == "decorated_definition":
            definition = child.child_by_field_name("definition")
            if definition is None:
                continue
            target = definition

        if target.type == "function_definition":
            kind = "function"
        elif target.type == "class_definition":
            kind = "class"
        else:
            continue

        start_line = child.start_point[0] + 1
        end_line = child.end_point[0] + 1
        snippet = "\n".join(lines[start_line - 1 : end_line])
        symbols.append(
            CodeSymbol(
                name=_extract_identifier(target, source_bytes),
                kind=kind,
                start_line=start_line,
                end_line=end_line,
                content=snippet,
            )
        )

    return symbols


def _parse_markdown(content: str) -> list[CodeSymbol]:
    """Split Markdown content into heading-delimited sections."""
    lines = content.splitlines()
    headings: list[tuple[int, str]] = []
    for idx, line in enumerate(lines, start=1):
        match = _MARKDOWN_HEADING_RE.match(line)
        if match:
            headings.append((idx, match.group(2)))

    if not headings:
        return []

    symbols: list[CodeSymbol] = []
    for i, (start_line, title) in enumerate(headings):
        end_line = headings[i + 1][0] - 1 if i + 1 < len(headings) else len(lines)
        snippet = "\n".join(lines[start_line - 1 : end_line])
        symbols.append(
            CodeSymbol(
                name=title,
                kind="section",
                start_line=start_line,
                end_line=end_line,
                content=snippet,
            )
        )
    return symbols


def parse_file(loaded_file: LoadedFile) -> ParsedFile:
    """Parse a loaded file into structural symbols where supported."""
    if loaded_file.language == "python":
        symbols = _parse_python(loaded_file.content)
    elif loaded_file.language == "markdown":
        symbols = _parse_markdown(loaded_file.content)
    else:
        symbols = []

    return ParsedFile(
        path=loaded_file.path,
        language=loaded_file.language,
        line_count=loaded_file.line_count,
        content=loaded_file.content,
        symbols=symbols,
    )
