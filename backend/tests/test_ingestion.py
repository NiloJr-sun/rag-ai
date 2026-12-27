"""Unit tests for structured chunks and batch embedding (T1.6, T1.7).

No database and no Ollama: chunking is pure, and embedding runs on a mock
transport.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from app import pipeline
from app.config import DEFAULT_TOP_K, ConfigError, top_k
from app.pipeline import (
    DuplicateSourceError,
    IngestResult,
    find_documents,
    source_name,
)
from app.rag.chunking import (
    Chunk,
    chunk_document,
    chunk_id_for,
    content_hash,
    document_id_for,
)
from app.rag.embeddings import EmbeddingError, embed_chunks

TEXT = "Alpha beta gamma. Delta epsilon zeta. Eta theta iota. Kappa lambda mu."
Handler = Callable[[httpx.Request], httpx.Response]


def _client(handler: Handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


# --- T1.6 -------------------------------------------------------------------


def test_chunks_carry_their_origin() -> None:
    chunks = chunk_document(TEXT, source="data/samples/sample.txt", max_size=40)
    assert chunks
    assert all(isinstance(c, Chunk) for c in chunks)
    assert all(c.source == "data/samples/sample.txt" for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_ids_are_stable_across_runs() -> None:
    """Re-ingesting the same file must reuse ids, or rows would duplicate."""
    first = chunk_document(TEXT, source="a.txt", max_size=40)
    second = chunk_document(TEXT, source="a.txt", max_size=40)
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert first[0].document_id == second[0].document_id


def test_different_sources_get_different_ids() -> None:
    a = chunk_document(TEXT, source="a.txt", max_size=40)
    b = chunk_document(TEXT, source="b.txt", max_size=40)
    assert a[0].document_id != b[0].document_id


def test_chunk_ids_are_positional_not_content_derived() -> None:
    """Editing a document must overwrite chunk 3, not mint a new id for it."""
    original = chunk_document(TEXT, source="a.txt", max_size=40)
    edited = chunk_document(TEXT.replace("Alpha", "Omega"), source="a.txt", max_size=40)
    assert original[0].chunk_id == edited[0].chunk_id
    assert original[0].text != edited[0].text


def test_id_helpers() -> None:
    document_id = document_id_for("a.txt")
    assert len(document_id) == 16
    assert chunk_id_for(document_id, 7) == f"{document_id}-0007"


def test_content_hash_changes_with_content() -> None:
    assert content_hash("one") == content_hash("one")
    assert content_hash("one") != content_hash("two")


def test_empty_document_yields_no_chunks() -> None:
    assert chunk_document("   ", source="a.txt") == []


# --- T1.7 -------------------------------------------------------------------


def test_embed_chunks_attaches_vectors_and_times_the_run() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embedding": [0.1, 0.2, 0.3]})

    chunks = chunk_document(TEXT, source="a.txt", max_size=40)
    with _client(handler) as client:
        run = embed_chunks(chunks, client=client)

    assert len(run.embedded) == len(chunks)
    assert run.failed == []
    assert [item.chunk for item in run.embedded] == chunks
    assert all(item.embedding == [0.1, 0.2, 0.3] for item in run.embedded)
    assert run.seconds >= 0.0
    assert run.seconds_per_chunk >= 0.0


def test_embed_chunks_raises_on_failure_by_default() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    chunks = chunk_document(TEXT, source="a.txt", max_size=40)
    with _client(handler) as client, pytest.raises(EmbeddingError):
        embed_chunks(chunks, client=client)


def test_embed_chunks_can_skip_failures() -> None:
    """Opt-in partial ingestion: record what failed, keep the rest."""
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 2:
            return httpx.Response(500, text="boom")
        return httpx.Response(200, json={"embedding": [1.0]})

    chunks = chunk_document(TEXT, source="a.txt", max_size=40)
    with _client(handler) as client:
        run = embed_chunks(chunks, client=client, skip_failures=True)

    assert len(run.failed) == 1
    assert len(run.embedded) == len(chunks) - 1
    assert "boom" in run.failed[0][1]


# --- T1.9 -------------------------------------------------------------------


def test_top_k_defaults_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RETRIEVAL_TOP_K", raising=False)
    assert top_k() == DEFAULT_TOP_K

    monkeypatch.setenv("RETRIEVAL_TOP_K", "12")
    assert top_k() == 12


def test_a_nonsense_top_k_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RETRIEVAL_TOP_K", "not-a-number")
    with pytest.raises(ConfigError, match="must be an integer"):
        top_k()

    monkeypatch.setenv("RETRIEVAL_TOP_K", "0")
    with pytest.raises(ConfigError, match="must be positive"):
        top_k()


# --- source identity ---------------------------------------------------------
#
# A document's id is derived from its source name, so every way in must agree
# on that name or the same file is stored twice.


@pytest.mark.parametrize(
    "name",
    [
        "sample.txt",
        "data/samples/sample.txt",
        "/abs/data/sample.txt",
        r"C:\docs\sample.txt",
    ],
)
def test_source_name_is_the_bare_filename(name: str) -> None:
    assert source_name(name) == "sample.txt"


def test_ingest_file_stores_under_the_filename_however_the_path_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "data").mkdir()
    file = tmp_path / "data" / "sample.txt"
    file.write_text(TEXT)
    monkeypatch.chdir(tmp_path)

    seen: list[str] = []

    def fake_ingest_text(text: str, *, source: str, **kwargs: Any) -> IngestResult:
        seen.append(source)
        return IngestResult(source, document_id_for(source), 1, 0, 0.0)

    monkeypatch.setattr(pipeline, "ingest_text", fake_ingest_text)
    for path in [Path("data/sample.txt"), Path("./data/sample.txt"), file]:
        pipeline.ingest_file(path, conn=None)  # type: ignore[arg-type]

    # Same identity as an upload of the same file, which only has "sample.txt".
    assert seen == ["sample.txt"] * 3


def test_find_documents_refuses_two_files_with_the_same_name(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "notes.md").write_text("one")
    (tmp_path / "b" / "notes.md").write_text("two")
    (tmp_path / "other.txt").write_text("three")

    with pytest.raises(DuplicateSourceError, match="notes.md"):
        find_documents(tmp_path)


def test_find_documents_still_finds_distinct_names(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "one.md").write_text("one")
    (tmp_path / "two.txt").write_text("two")
    (tmp_path / "skip.toml").write_text("no")

    assert [p.name for p in find_documents(tmp_path)] == ["one.md", "two.txt"]
