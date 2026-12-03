"""How loud the caller's raw audio is, second by second, for the logs.

Live calls of 2026-12-03 (10:05 and 10:06): after the caller's first "Um"
the STT heard nothing for 20-30 s although audio frames kept arriving, and
the agent asked "Ste še na liniji?" while the caller was talking. A Soniox
test straight after transcribed fine, so the question was whether the
caller's audio itself had gone silent on the way in (phone, mobile network,
SIP) or was lost after it reached us. This reads the caller's track as it
arrives, before noise cancellation, and keeps the peak level of each second,
so the next such call answers that from the log.

Logging only: it never changes what the agent hears or does.
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections import deque

from livekit import rtc

logger = logging.getLogger("receptionistplus-worker")

# Below this the caller's line is effectively silent (speech on a phone line
# peaks around -30 to -10 dBFS; line noise sits near -60 or lower).
SILENT_DBFS = -55.0
WINDOW_SEC = 60


def frame_peak_dbfs(frame: rtc.AudioFrame) -> float:
    """Peak level of one 16-bit frame in dBFS (-120 for digital silence)."""
    data = frame.data
    if not isinstance(data, memoryview) or data.format != "h":
        data = memoryview(bytes(data)).cast("h")
    if len(data) == 0:
        return -120.0
    peak = max(max(data), -min(data))
    if peak <= 0:
        return -120.0
    return 20.0 * math.log10(peak / 32768.0)


class CallerLevel:
    """Peak dBFS per second of the caller's audio, the last WINDOW_SEC."""

    def __init__(self) -> None:
        self.seconds: deque[float] = deque(maxlen=WINDOW_SEC)
        self.frames = 0
        self._task: asyncio.Task | None = None

    def start(self, participant: rtc.RemoteParticipant) -> None:
        self._task = asyncio.create_task(self._run(participant), name="caller_level")

    async def _run(self, participant: rtc.RemoteParticipant) -> None:
        try:
            # 8 kHz is the phone line's own rate: no detail lost, least work.
            stream = rtc.AudioStream.from_participant(
                participant=participant,
                track_source=rtc.TrackSource.SOURCE_MICROPHONE,
                sample_rate=8000,
                num_channels=1,
            )
        except Exception as exc:
            logger.warning("caller level: no audio stream (%r)", exc)
            return
        second_peak = -120.0
        second_samples = 0
        try:
            async for event in stream:
                frame = event.frame
                self.frames += 1
                second_peak = max(second_peak, frame_peak_dbfs(frame))
                second_samples += frame.samples_per_channel
                if second_samples >= frame.sample_rate:
                    self.seconds.append(second_peak)
                    second_peak = -120.0
                    second_samples = 0
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("caller level: stream ended (%r)", exc)
        finally:
            try:
                await stream.aclose()
            except Exception:
                pass

    def describe(self, last_sec: int) -> str:
        """"-62 -61 -24 -18 ..." for the last `last_sec` seconds, oldest first."""
        values = list(self.seconds)[-last_sec:]
        if not values:
            return f"no audio frames (frames={self.frames})"
        loud = sum(1 for v in values if v > SILENT_DBFS)
        levels = " ".join(f"{v:.0f}" for v in values)
        return f"{loud}/{len(values)} s above {SILENT_DBFS:.0f} dBFS [{levels}]"

    async def aclose(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
