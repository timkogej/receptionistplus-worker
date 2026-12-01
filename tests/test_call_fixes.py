"""Half-hour notes, voice volume, non-strict tools (live call 2026-11-30)."""

from __future__ import annotations

import os
import unittest
from array import array
from unittest import mock

from agent.spoken_time import half_hour_note

try:
    from livekit import rtc
    from livekit.agents import llm

    from agent import worker as W
    from agent.audio_gain import env_volume, scale_frame
    from agent.llm_factory import ClaudeLLM
except ImportError:  # pragma: no cover
    W = None


class HalfHour(unittest.TestCase):
    def test_note(self):
        self.assertEqual(half_hour_note("Najbolj mi ustreza pol treh."), "pol treh = 2:30 / 14:30")
        self.assertEqual(half_hour_note("ob pól enih"), "pol enih = 0:30 / 12:30")
        self.assertEqual(half_hour_note("Pol dvanajstih"), "pol dvanajstih = 11:30 / 23:30")
        self.assertIsNone(half_hour_note("ob treh, pol ure"))
        self.assertIsNone(half_hour_note("pol treh", "hr"))


@unittest.skipIf(W is None, "livekit not installed")
class Worker(unittest.TestCase):
    def test_context_copy_only(self):
        ctx = llm.ChatContext()
        ctx.add_message(role="assistant", content="Torej ob pol treh popoldan. Je tako prav?")
        ctx.add_message(role="user", content="Ja.")
        out = W.with_half_hour_notes(ctx, "sl")
        self.assertIn("14:30", out.items[1].text_content)
        self.assertEqual(ctx.items[1].text_content, "Ja.")
        self.assertEqual(out.items[0].text_content, ctx.items[0].text_content)

    def test_gain(self):
        f = rtc.AudioFrame(array("h", [1000, -32768]).tobytes(), 24000, 1, 2)
        self.assertEqual(list(array("h", bytes(scale_frame(f, 0.5).data))), [500, -16384])

    def test_env_volume(self):
        for raw, want in (("0.3", 0.3), ("x", 0.5), ("2", 0.5), ("nan", 0.5), ("", 0.5)):
            with mock.patch.dict(os.environ, {"V": raw}):
                self.assertEqual(env_volume("V", 0.5), want)

    def test_strict_only_when_ready(self):
        import asyncio

        @W.function_tool
        async def ping(name: str) -> str:
            """Ping."""
            return name

        async def flags():
            model = ClaudeLLM(model="claude-haiku-5-5", api_key="x", caching="ephemeral")
            out = []

            async def create(**kw):
                body = {**kw, **(kw.get("extra_body") or {})}
                out.append(body["tools"][-1].get("strict"))
                out.append("cache_control" in body["tools"][-1])
                out.append("thinking" in body)

                raise RuntimeError("stop")

            model._client = mock.Mock()
            model._client.messages.create = create
            for ready in (True, False):
                model.strict_ready = ready
                ctx = llm.ChatContext()
                ctx.add_message(role="user", content="x")
                stream = model.chat(chat_ctx=ctx, tools=[ping], conn_options=W.APIConnectOptions(max_retry=0))
                try:
                    async for _ in stream:
                        pass
                except Exception:
                    pass
            return out

        self.assertEqual(asyncio.run(flags()), [True, True, True, None, True, True])

    def test_warm_up_restores_strict(self):
        import asyncio
        seen = []

        class Stream:
            async def __aiter__(self):
                yield 1

            async def aclose(self):
                pass

        class Fake:
            _opts = mock.Mock(caching="ephemeral")
            strict_ready = True

            def chat(self, **kw):
                seen.append(self.strict_ready)
                return Stream()

        fake = Fake()
        asyncio.run(W._warm_prompt_cache(fake, mock.Mock(instructions="x", tools=[])))
        self.assertEqual(sorted(seen), [False, True])
        self.assertTrue(fake.strict_ready)


if __name__ == "__main__":
    unittest.main()
