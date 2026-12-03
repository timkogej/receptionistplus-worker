"""Hedged LLM requests: if Claude has not started answering after a short
wait, the fallback model is asked as well, and whichever starts first answers.

FallbackAdapter only moves on once Claude has failed outright, after its
attempt_timeout: in the live call of 2026-12-02 Claude hung on 3 of 14
requests, and each cost 3.5 s of silence plus the fallback's own first token
(up to 2 s with a cold cache), 10.6 s in all on one turn. Claude's normal
first token is 1.7-2.2 s, so a second request goes out at HEDGE_AFTER_SEC
instead, and the slower of the two is closed as soon as the other one starts.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
from typing import Any, AsyncIterator

logger = logging.getLogger("receptionistplus-worker")

# Just above Claude's usual first token (live calls 2026-12-02: 1.7-2.2 s).
HEDGE_AFTER_SEC = 2.4
# Claude may still answer after the hedge goes out; past this it is dropped.
PRIMARY_TIMEOUT_SEC = 10.0


def split_fallback(session_llm: Any) -> tuple[Any, Any | None]:
    """(primary, backup) of a FallbackAdapter; (llm, None) for a single LLM."""
    instances = getattr(session_llm, "_llm_instances", None)
    if instances and len(instances) >= 2:
        return instances[0], instances[1]
    return session_llm, None


async def _close(stream: Any, task: asyncio.Future | None) -> None:
    if task is not None and not task.done():
        task.cancel()
        await asyncio.wait({task})
    if task is not None and task.done() and not task.cancelled():
        task.exception()  # retrieved: a loser's error is not worth a warning
    try:
        await stream.aclose()
    except Exception:
        pass


async def hedged_chat(
    primary: Any,
    backup: Any | None,
    *,
    chat_ctx: Any,
    tools: list,
    tool_choice: Any,
    conn_options: Any,
    hedge_after: float = HEDGE_AFTER_SEC,
) -> AsyncIterator[Any]:
    """Chunks from `primary`, or from `backup` when that starts first after
    `hedge_after`. Raises only when both fail."""

    def open_stream(model: Any, timeout: float | None):
        opts = conn_options
        if timeout is not None:
            opts = dataclasses.replace(conn_options, timeout=timeout, max_retry=0)
        return model.chat(chat_ctx=chat_ctx, tools=tools, tool_choice=tool_choice, conn_options=opts)

    p_stream = open_stream(primary, PRIMARY_TIMEOUT_SEC if backup is not None else None)
    p_it = p_stream.__aiter__()
    p_first = asyncio.ensure_future(p_it.__anext__())
    b_stream = b_it = b_first = None
    winner = None  # (stream, iterator, first chunk)
    try:
        done, _ = await asyncio.wait({p_first}, timeout=hedge_after if backup is not None else None)
        if p_first in done and not p_first.cancelled() and isinstance(p_first.exception(), StopAsyncIteration):
            return  # an empty reply is a reply
        if p_first in done and not _failed(p_first):
            winner = (p_stream, p_it, p_first.result())
        elif backup is not None:
            if p_first not in done:
                logger.warning("llm hedge: no first token after %.1fs, asking %s too", hedge_after, _name(backup))
            b_stream = open_stream(backup, None)
            b_it = b_stream.__aiter__()
            b_first = asyncio.ensure_future(b_it.__anext__())
            pending = {b_first} if p_first in done else {p_first, b_first}
            while pending and winner is None:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for task in (p_first, b_first):  # Claude wins a tie
                    if task in done and not _failed(task):
                        if task is p_first:
                            winner = (p_stream, p_it, task.result())
                        else:
                            winner = (b_stream, b_it, task.result())
                            logger.info("llm hedge: %s answered first", _name(backup))
                        break
        if winner is None:
            for task in (b_first, p_first):
                if task is not None and task.done() and not task.cancelled():
                    exc = task.exception()
                    if isinstance(exc, StopAsyncIteration):
                        return  # an empty reply is a reply
                    if exc is not None:
                        raise exc
            return
        # Close the other request before streaming on.
        if winner[0] is p_stream and b_stream is not None:
            await _close(b_stream, b_first)
            b_stream = None
        elif winner[0] is b_stream:
            await _close(p_stream, p_first)
            p_stream = None
        stream, it, first = winner
        yield first
        async for chunk in it:
            yield chunk
    finally:
        for stream, task in ((p_stream, p_first), (b_stream, b_first)):
            if stream is not None:
                await _close(stream, task)


def _failed(task: asyncio.Future) -> bool:
    """Done with an error (StopAsyncIteration counts: no chunk at all)."""
    return task.cancelled() or task.exception() is not None


def _name(model: Any) -> str:
    return str(getattr(model, "model", None) or getattr(model, "label", "fallback"))
