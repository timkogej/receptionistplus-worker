"""hedged_llm: the fallback is asked when Claude is slow, the first to start answers."""

import asyncio
import dataclasses

import unittest

from agent import hedged_llm
from agent.hedged_llm import hedged_chat


@dataclasses.dataclass
class Opts:
    timeout: float = 10.0
    max_retry: int = 3


class Stream:
    def __init__(self, delay, chunks, fail=None):
        self.delay, self.chunks, self.fail, self.closed = delay, list(chunks), fail, False

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        await asyncio.sleep(self.delay)
        if self.fail:
            raise self.fail
        for c in self.chunks:
            yield c

    async def aclose(self):
        self.closed = True


class Model:
    def __init__(self, label, stream):
        self.label, self.stream, self.calls = label, stream, 0

    def chat(self, **kw):
        self.calls += 1
        return self.stream


async def run(primary, backup, hedge_after=0.05):
    return [c async for c in hedged_chat(
        primary, backup, chat_ctx=None, tools=[], tool_choice=None,
        conn_options=Opts(), hedge_after=hedge_after)]


class HedgedChat(unittest.TestCase):
    def test_fast_primary_no_hedge(self):
        p, b = Model("claude", Stream(0, ["a", "b"])), Model("gpt", Stream(0, ["x"]))
        assert asyncio.run(run(p, b)) == ["a", "b"]
        assert b.calls == 0


    def test_slow_primary_backup_wins_and_primary_closed(self):
        p, b = Model("claude", Stream(1.0, ["a"])), Model("gpt", Stream(0, ["x", "y"]))
        assert asyncio.run(run(p, b)) == ["x", "y"]
        assert p.stream.closed


    def test_slow_primary_still_wins_if_first(self):
        p, b = Model("claude", Stream(0.1, ["a"])), Model("gpt", Stream(1.0, ["x"]))
        assert asyncio.run(run(p, b)) == ["a"]
        assert b.stream.closed


    def test_primary_error_uses_backup(self):
        p, b = Model("claude", Stream(0, [], fail=RuntimeError("down"))), Model("gpt", Stream(0, ["x"]))
        assert asyncio.run(run(p, b)) == ["x"]


    def test_both_fail_raises(self):
        p = Model("claude", Stream(0, [], fail=RuntimeError("down")))
        b = Model("gpt", Stream(0, [], fail=ValueError("also")))
        with unittest.TestCase().assertRaises(ValueError):
            asyncio.run(run(p, b))


    def test_split_fallback(self):
        class FA:
            _llm_instances = ["p", "b"]
        assert hedged_llm.split_fallback(FA()) == ("p", "b")
        assert hedged_llm.split_fallback("x") == ("x", None)


if __name__ == "__main__":
    unittest.main()
