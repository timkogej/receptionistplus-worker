"""Caller audio level for the logs (agent/caller_level.py)."""

import struct
import unittest

try:
    from livekit import rtc
    from agent.caller_level import CallerLevel, frame_peak_dbfs
except ImportError:  # pragma: no cover
    rtc = None


def _frame(samples):
    return rtc.AudioFrame(struct.pack(f"<{len(samples)}h", *samples), 8000, 1, len(samples))


@unittest.skipIf(rtc is None, "livekit not installed")
class CallerLevelTest(unittest.TestCase):
    def test_peak(self):
        self.assertEqual(frame_peak_dbfs(_frame([0] * 80)), -120.0)
        self.assertAlmostEqual(frame_peak_dbfs(_frame([0, -16384, 100])), -6.02, places=1)

    def test_describe(self):
        level = CallerLevel()
        self.assertIn("no audio frames", level.describe(5))
        level.seconds.extend([-70.0, -20.0, -65.0])
        self.assertEqual(level.describe(5), "1/3 s above -55 dBFS [-70 -20 -65]")
