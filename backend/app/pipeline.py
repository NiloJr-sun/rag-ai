"""End-to-end ingestion: file -> chunks -> embeddings -> Supabase.

Ties together T1.6, T1.7 and T1.8. Reading the file happens here rather than
in chunking.py so the chunkers stay pure functions over strings -- the text
will arrive from an upload at T2.2 and from Google Drive at T5.3, neither of
which has a path on disk.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import httpx
import psycopg

from app.rag.chunking import DEFAULT_CHUNK_SIZE, chunk_document, content_hash
from app.rag.embeddings import embed_chunks
from app.rag.generation import Answer, Turn, generate_answer, rewrite_question
from app.rag.retrieval import search
from app.storage import supabase

SUPPORTED_SUFFIXES = {".txt", ".md"}


class DuplicateSourceError(ValueError):
    """Two files in one ingest would be stored under the same source name."""


def source_name(name: str) -> str:
    """The identity a document is stored under: its bare filename.

    Every way in has to agree on this, or the same file ingested two ways is
    stored twice. A browser upload only ever carries the filename, so that is
    the one thing the CLI, the API and (at T5) a Drive sync all have. A full
    path would also differ by working directory: ``./data/x.txt``,
    ``data/x.txt`` and an absolute path would be three documents.

    The cost: two files with the same name in different folders are the same
    document, and the later one replaces the earlier. find_documents refuses
    such a batch rather than letting that happen silently.
    """
    # Some clients send a full Windows path as the upload filename.
    return name.replace("\\", "/").rsplit("/", 1)[-1]


@dataclass
class IngestResult:
    source: str
    document_id: str
    chunks_stored: int
    chunks_failed: int
    seconds: float

    def __str__(self) -> str:
        failed = f", {self.chunks_failed} failed" if self.chunks_failed else ""
        return (
            f"{self.source}: {self.chunks_stored} chunks{failed} in {self.seconds:.2f}s"
        )


def ingest_file(
    path: Path,
    *,
    conn: psycopg.Connection,
    client: httpx.Client | None = None,
    max_size: int = DEFAULT_CHUNK_SIZE,
    skip_failures: bool = False,
) -> IngestResult:
    """Chunk, embed and store one text file."""
    return ingest_text(
        path.read_text(),
        source=source_name(path.name),
        conn=conn,
        client=client,
        max_size=max_size,
        skip_failures=skip_failures,
    )


def ingest_text(
    text: str,
    *,
    source: str,
    conn: psycopg.Connection,
    client: httpx.Client | None = None,
    max_size: int = DEFAULT_CHUNK_SIZE,
    skip_failures: bool = False,
) -> IngestResult:
    """Chunk, embed and store text that is already in memory.

    Separate from ingest_file because an upload (T2.2) and a Drive download
    (T5.3) arrive as bytes with no path on disk. ``source`` is the identity
    the document is stored under, so re-uploading the same filename updates
    the existing rows rather than duplicating them.
    """
    chunks = chunk_document(text, source=source, max_size=max_size)
    run = embed_chunks(chunks, client=client, skip_failures=skip_failures)

    document_id = chunks[0].document_id if chunks else ""
    if chunks:
        supabase.upsert_document(
            conn,
            document_id=document_id,
            source=source,
            content_hash=content_hash(text),
        )
        supabase.replace_chunks(conn, document_id, run.embedded)
        # One transaction per document, so a failure part-way through a
        # directory leaves earlier documents intact and this one absent.
        conn.commit()

    return IngestResult(
        source=source,
        document_id=document_id,
        chunks_stored=len(run.embedded),
        chunks_failed=len(run.failed),
        seconds=run.seconds,
    )


def find_documents(target: Path) -> list[Path]:
    """Every supported file at ``target``, which may be a file or a directory.

    Raises DuplicateSourceError if two of them share a filename: they would be
    stored as one document, and whichever ran last would silently win.
    """
    if target.is_file():
        return [target] if target.suffix.lower() in SUPPORTED_SUFFIXES else []
    paths = sorted(
        p
        for p in target.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    )
    by_name: dict[str, list[Path]] = {}
    for path in paths:
        by_name.setdefault(source_name(path.name), []).append(path)
    clashes = {name: found for name, found in by_name.items() if len(found) > 1}
    if clashes:
        lines = [
            f"  {name}: {', '.join(str(p) for p in found)}"
            for name, found in sorted(clashes.items())
        ]
        raise DuplicateSourceError(
            "Documents are stored by filename, so these would overwrite each "
            "other. Rename one of each:\n" + "\n".join(lines)
        )
    return paths


def ingest_path(
    target: Path,
    *,
    conn: psycopg.Connection,
    client: httpx.Client | None = None,
    max_size: int = DEFAULT_CHUNK_SIZE,
    skip_failures: bool = False,
) -> list[IngestResult]:
    """Ingest every supported document at ``target``."""
    return [
        ingest_file(
            path,
            conn=conn,
            client=client,
            max_size=max_size,
            skip_failures=skip_failures,
        )
        for path in find_documents(target)
    ]


def answer_question(
    question: str,
    *,
    conn: psycopg.Connection,
    client: httpx.Client | None = None,
    top_k: int | None = None,
    history: Sequence[Turn] = (),
) -> Answer:
    """The query half of the loop: question -> retrieve -> answer.

    ``top_k`` is passed through untouched, so an explicit 0 reaches
    search_chunks and is rejected there rather than being mistaken for
    "unspecified" and silently replaced by the default.

    With history present, the question is first rewritten to stand on its
    own before being embedded. Retrieval matches words, not intent: "How
    about for cats?" is mostly function words, and searching it verbatim
    returns chunks about whatever else the corpus holds. The model still
    sees the original question and the full history -- only the search uses
    the rewrite.
    """
    search_query = rewrite_question(question, history, client=client)
    matches = search(conn, search_query, top_k=top_k, client=client)
    answer = generate_answer(question, matches, client=client, history=history)
    if search_query != question:
        answer = replace(answer, search_query=search_query)
    return answer
