"""Heading-aware recursive chunker with deterministic SHA-256 provenance IDs."""

from __future__ import annotations

import hashlib
import re

from rag_kit.errors import IngestionError
from rag_kit.models import Chunk, DocumentInput

_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _split_sections(content: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    current_heading = "Overview"
    buf: list[str] = []
    for line in content.splitlines():
        m = _HEADING_RE.match(line)
        if m:
            body = "\n".join(buf).strip()
            if body:
                sections.append((current_heading, body))
            current_heading = m.group(2).strip()
            buf = []
        else:
            buf.append(line)
    tail = "\n".join(buf).strip()
    if tail:
        sections.append((current_heading, tail))
    return sections


def _window_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        if end < len(text):
            # Prefer snapping back to a paragraph or sentence boundary
            boundary = max(text.rfind("\n\n", start, end), text.rfind(". ", start, end))
            if boundary > start + max_chars // 2:
                end = boundary + (1 if text[boundary] == "." else 2)
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap_chars)
    return chunks


def chunk_document(
    tenant_id: str,
    doc: DocumentInput,
    *,
    max_chars: int = 800,
    overlap_chars: int = 120,
) -> list[Chunk]:
    if max_chars <= overlap_chars or max_chars < 64:
        raise IngestionError("max_chars must be >= 64 and strictly greater than overlap_chars.")

    sections = _split_sections(doc.content)
    if not sections:
        raise IngestionError(f"Document {doc.doc_id} produced zero non-empty sections.")

    out: list[Chunk] = []
    idx = 0
    for section_name, body in sections:
        for piece in _window_text(body, max_chars=max_chars, overlap_chars=overlap_chars):
            digest = _sha256(f"{tenant_id}|{doc.doc_id}|{section_name}|{piece}")
            chunk_id = f"{doc.doc_id}:c{idx:03d}"
            out.append(
                Chunk(
                    tenant_id=tenant_id,
                    doc_id=doc.doc_id,
                    chunk_id=chunk_id,
                    title=doc.title or doc.doc_id,
                    section=section_name,
                    content=piece,
                    content_hash=digest,
                    source_uri=doc.source_uri,
                    allowed_groups=doc.allowed_groups,
                    metadata=doc.metadata,
                )
            )
            idx += 1
    return out
