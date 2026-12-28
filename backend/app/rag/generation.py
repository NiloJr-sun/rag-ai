"""Turning retrieved chunks into an answer (T1.10).

The model never sees the corpus. Retrieved text is pasted into the prompt,
and the system instruction tells the model to use only that -- which is the
whole mechanism behind RAG, and the whole reason it can still go wrong: a
model asked about a topic it already knows will happily answer from memory
instead. T3.5 measures that as faithfulness.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from app.config import chat_model, ollama_base_url
from app.rag.embeddings import ollama_error_detail
from app.storage.supabase import ChunkMatch

# Generation is far slower than embedding -- a few seconds warm, much longer on
# a cold model load -- so it gets its own budget rather than borrowing the
# embedding client's 60s.
DEFAULT_TIMEOUT_SECONDS = 300.0

# Ollama's own default context window is small (2048 tokens on many builds) and
# it truncates SILENTLY: raise RETRIEVAL_TOP_K enough and the retrieved chunks
# fall off the end of the prompt with no error, leaving the model to answer
# from memory. Setting it explicitly makes the ceiling visible.
DEFAULT_NUM_CTX = 8192

# How many previous exchanges to carry. Each turn adds its question and answer
# to every subsequent prompt, so this is bounded on purpose: Ollama truncates a
# prompt that outgrows num_ctx SILENTLY, and the symptom would be the model
# forgetting the start of the conversation with nothing in the logs.
MAX_HISTORY_TURNS = 6

SYSTEM_PROMPT = """You answer questions using only the numbered context below.

Rules:
- Use only information from the context. Do not add anything you know from
  elsewhere, even if you are confident it is correct.
- Cite the context you used with its number, like [1] or [2].
- If the context does not contain the answer, reply exactly:
  Apologies, but I don't have that information.

Context:
{context}"""


REWRITE_PROMPT = """\
Write one sentence that would plausibly answer the user's latest message.

That sentence is not shown to anyone. It is embedded and used to search a
document collection, which stores statements rather than questions -- so a
statement finds the right passage far better than a question or a keyword
does. Being factually wrong is acceptable; being on-topic and in the right
register is what matters.

Resolve anything that refers back -- pronouns, "that one", an elided subject
-- using the conversation above.

Rules:
- Reply with the sentence and nothing else. No preamble, no quotes.
- Write it as a plain statement of fact, not a question.
- One sentence."""

# A rewrite is a search query, not prose. Anything much longer than this means
# the model explained itself instead of answering, so the original is safer.
MAX_REWRITE_CHARS = 200


class GenerationError(RuntimeError):
    """Ollama did not return a usable answer."""


@dataclass(frozen=True)
class Turn:
    """One completed exchange, for carrying into later questions."""

    question: str
    answer: str


@dataclass(frozen=True)
class Answer:
    """A generated answer and the chunks it was given to work from."""

    text: str
    sources: list[ChunkMatch]
    seconds: float
    prompt_tokens: int
    response_tokens: int
    search_query: str = ""
    """What retrieval actually searched for. Empty when it was the question
    itself; set when a follow-up was rewritten to stand on its own."""

    @property
    def is_refusal(self) -> bool:
        """Whether the model declined for lack of context.

        Not a failure: refusing beats inventing an answer, and T3.5 checks
        that a question with no supporting context produces exactly this.
        """
        return self.text.strip().startswith(
            "Apologies, but I don't have that information."
        )


def build_context(matches: Sequence[ChunkMatch]) -> str:
    """Render chunks as numbered blocks the model can cite by number."""
    return "\n\n".join(
        f"[{number}] {match.content}" for number, match in enumerate(matches, start=1)
    )


def build_messages(
    question: str,
    matches: Sequence[ChunkMatch],
    history: Sequence[Turn],
) -> list[dict[str, str]]:
    """Assemble the chat messages: rules, prior turns, then this question.

    Only the current turn's chunks are sent. Earlier turns contribute their
    question and answer but not the context they used, which keeps the prompt
    from growing by a few hundred tokens of chunks per exchange.
    """
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT.format(
                context=build_context(matches) or "(no context found)"
            ),
        }
    ]
    for turn in history[-MAX_HISTORY_TURNS:]:
        messages.append({"role": "user", "content": turn.question})
        messages.append({"role": "assistant", "content": turn.answer})
    messages.append({"role": "user", "content": question})
    return messages


def _chat(
    messages: list[dict[str, str]],
    *,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """POST a chat completion and return the parsed body.

    Shared by generate_answer and rewrite_question so both get the same
    options and the same error handling.
    """
    owned_client = client is None
    client = client or httpx.Client(timeout=DEFAULT_TIMEOUT_SECONDS)
    try:
        response = client.post(
            f"{ollama_base_url()}/api/chat",
            json={
                "model": chat_model(),
                # Ollama streams newline-delimited JSON by default, which
                # would make .json() fail on the second line. T4.4 turns
                # streaming back on deliberately.
                "stream": False,
                # Ollama defaults to temperature 0.8, at which the same
                # question answered or refused at random across runs. 0.2 is
                # much steadier but still samples -- set it to 0 for the
                # reproducibility T3's evaluation suite will want.
                "options": {
                    "temperature": 0.2,
                    "num_ctx": DEFAULT_NUM_CTX,
                },
                "messages": messages,
            },
        )
        response.raise_for_status()
        body: dict[str, Any] = response.json()
        return body
    except httpx.HTTPStatusError as exc:
        raise GenerationError(
            f"Ollama returned {exc.response.status_code}: {ollama_error_detail(exc)}"
        ) from exc
    except httpx.HTTPError as exc:
        raise GenerationError(f"Request to Ollama failed: {exc}") from exc
    finally:
        if owned_client:
            client.close()


def generate_answer(
    question: str,
    matches: Sequence[ChunkMatch],
    *,
    client: httpx.Client | None = None,
    history: Sequence[Turn] = (),
) -> Answer:
    """Ask the chat model ``question``, grounded in ``matches``.

    ``history`` carries previous exchanges so follow-ups can refer back. It
    reaches the model only -- retrieval happens before this, in
    app.pipeline.answer_question, which uses rewrite_question first.
    """
    if not question.strip():
        raise GenerationError("Cannot answer an empty question")

    started = time.perf_counter()
    body = _chat(build_messages(question, matches, history), client=client)

    content = body.get("message", {}).get("content")
    if not content:
        raise GenerationError(
            f"No answer returned for model {chat_model()!r}: {body.get('error', body)}"
        )

    return Answer(
        text=content.strip(),
        sources=list(matches),
        seconds=time.perf_counter() - started,
        prompt_tokens=int(body.get("prompt_eval_count") or 0),
        response_tokens=int(body.get("eval_count") or 0),
    )


def rewrite_question(
    question: str,
    history: Sequence[Turn],
    *,
    client: httpx.Client | None = None,
) -> str:
    """Turn a follow-up into a query that stands on its own.

    Retrieval embeds words, not intent. "How about for cats?" is mostly
    function words -- how, about, for -- so the one word that matters barely
    registers and the chunk about cats is never fetched.

    What gets embedded instead is a hypothetical *answer* (the HyDE
    technique). Measured against this corpus, for that exact follow-up:

        verbatim follow-up     cat chunk not in top 5
        "cats"                 rank 2, top score 0.555
        "random fact about cats"   rank 3, top score 0.586
        hypothetical answer    rank 1, top score 0.728

    The corpus holds statements, so a statement lands nearer than a question.
    The hypothetical may be factually wrong -- it only steers the search, and
    the answer is still generated from the real chunks it finds.

    Returns ``question`` unchanged when there is no history to resolve against,
    and falls back to it on any failure: a worse search beats no answer.
    """
    if not history or not question.strip():
        return question

    conversation = "\n".join(
        f"User: {turn.question}\nAssistant: {turn.answer}"
        for turn in history[-MAX_HISTORY_TURNS:]
    )
    try:
        body = _chat(
            [
                {"role": "system", "content": REWRITE_PROMPT},
                {
                    "role": "user",
                    "content": f"{conversation}\n\nLatest message: {question}",
                },
            ],
            client=client,
        )
    except GenerationError:
        # Never let the rewrite break the answer it was meant to improve.
        return question

    rewritten = str(body.get("message", {}).get("content", "")).strip().strip('"')
    if not rewritten or len(rewritten) > MAX_REWRITE_CHARS:
        return question
    return rewritten
