"""Volume of the agent's own voice.

Soniox has no volume setting and Nina is rendered hot (measured 2026-12-01:
speech at -17 dBFS, peaks at -1), which is loud on a phone. VOICE_VOLUME
scales it: 1.0 = as rendered, 0.5 = 6 dB quieter.
"""

from __future__ import annotations

import logging
import math
import os

import numpy as np
from livekit import rtc

logger = logging.getLogger("receptionistplus-worker.audio_gain")


def env_volume(name: str, default: float) -> float:
    """A 0-1 volume from the env; anything unusable is the default."""
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not 0.0 <= value <= 1.0:  # also false for NaN
        logger.warning("ignoring %s=%r (expected 0-1)", name, raw)
        return default
    return value


VOICE_VOLUME = env_volume("VOICE_VOLUME", 0.5)


def scale_frame(frame: rtc.AudioFrame, volume: float) -> rtc.AudioFrame:
    if volume == 1.0:
        return frame
    samples = np.frombuffer(frame.data, dtype=np.int16).astype(np.float32) * volume
    return rtc.AudioFrame(
        data=samples.astype(np.int16).tobytes(),
        sample_rate=frame.sample_rate,
        num_channels=frame.num_channels,
        samples_per_channel=frame.samples_per_channel,
        userdata=frame.userdata,
    )


async def scaled(frames, volume: float = VOICE_VOLUME):
    async for frame in frames:
        yield scale_frame(frame, volume)
