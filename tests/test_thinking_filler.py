"""The "Trenutek." a slow reply starts with (agent/worker.py). Needs the
worker's runtime dependencies; skipped without them."""

from __future__ import annotations

import asyncio
import unittest

try:
    from agent import worker as W
except ImportError:  # pragma: no cover - no livekit in this interpreter
    W = None


async def _stream(delay: float, parts):
    await asyncio.sleep(delay)
    for p in parts:
        yield p


def _collect(stream):
    async def go():
        out = []
        async for item in stream:
            out.append(item if isinstance(item, str) else item.delta.content)
        return out
    return asyncio.run(go())


@unittest.skipIf(W is None, "livekit not installed")
class ThinkingFiller(unittest.TestCase):
    def test_slow_reply_starts_with_the_filler(self):
        out = _collect(W._with_thinking_filler(_stream(0.2, ["Ja."]), lambda: "Trenutek.", 0.05))
        self.assertEqual(out, ["Trenutek. ", "Ja."])

    def test_fast_reply_has_none(self):
        out = _collect(W._with_thinking_filler(_stream(0.0, ["Ja.", " Seveda."]), lambda: "Trenutek.", 0.5))
        self.assertEqual(out, ["Ja.", " Seveda."])

    def test_empty_slow_stream(self):
        out = _collect(W._with_thinking_filler(_stream(0.1, []), lambda: "Trenutek.", 0.02))
        self.assertEqual(out, ["Trenutek. "])

    def test_watchdog_ignores_the_filler(self):
        self.assertEqual(W._without_thinking_filler("Samo trenutek. Masaža traja trideset minut."),
                         "Masaža traja trideset minut.")
        self.assertEqual(W._without_thinking_filler("Preverim termine."), "Preverim termine.")

    def test_reply_own_moment_is_not_repeated(self):
        from livekit.agents import llm

        def chunks(*parts):
            return [llm.ChatChunk(id="x", delta=llm.ChoiceDelta(role="assistant", content=p)) for p in parts]

        out = _collect(W._with_thinking_filler(
            _stream(0.2, chunks("Samo trenutek", ", vpisujem", ".")), lambda: "Trenutek.", 0.05))
        self.assertEqual("".join(out), "Trenutek. Vpisujem.")
        out = _collect(W._with_thinking_filler(
            _stream(0.2, chunks("Masaža glave", " je pri nas.")), lambda: "Trenutek.", 0.05))
        self.assertEqual("".join(out), "Trenutek. Masaža glave je pri nas.")

    def test_strip_leading_moment(self):
        self.assertEqual(W._strip_leading_moment("Še trenutek, prosim. Pogledam."), "Pogledam.")
        self.assertEqual(W._strip_leading_moment("Trenutek."), "Trenutek.")
        self.assertEqual(W._strip_leading_moment("Pogledam."), "Pogledam.")

    def test_later_reply_filler_timing(self):
        import time
        agent = W.ReceptionistAgent.__new__(W.ReceptionistAgent)
        agent.reply_wait_since = lambda: None
        self.assertIsNone(agent._later_filler_after())
        agent.reply_wait_since = lambda: time.monotonic() - 1.0
        self.assertAlmostEqual(agent._later_filler_after(), W.LATER_FILLER_AFTER_SILENCE_SEC - 1.0, delta=0.05)
        agent.reply_wait_since = lambda: time.monotonic() - 10.0
        self.assertEqual(agent._later_filler_after(), W.THINKING_FILLER_MIN_SEC)

    def test_interrupted_before_the_first_chunk(self):
        closed = []

        async def slow():
            try:
                await asyncio.sleep(5)
                yield "Ja."
            finally:
                await asyncio.sleep(0.01)
                closed.append(True)

        async def go():
            async def read():
                async for _ in W._with_thinking_filler(slow(), lambda: "Trenutek.", 2):
                    pass
            task = asyncio.ensure_future(read())
            await asyncio.sleep(0.05)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        asyncio.run(go())
        self.assertEqual(closed, [True])


if __name__ == "__main__":
    unittest.main()
