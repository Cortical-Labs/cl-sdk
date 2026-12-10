"""Tests for playback producer timing."""
from __future__ import annotations

import asyncio
import time
from pathlib import Path

import numpy as np
import pytest
from cl._sim.playback._playback_producer import DEFAULT_PLAYBACK_TICK_RATE_HZ, PlaybackProducer, PlaybackProducerWorker
from cl._sim.visualisation._websocket_subprocess import BufferReader, SubprocessLiveReader

from ._playback_test_helpers import DURATION, START, WAVEFORM, write_recording


def _make_worker() -> PlaybackProducerWorker:
    """Create an unstarted playback worker for testing its timing state."""
    return PlaybackProducerWorker(
        replay_file_path  = "unused.h5",
        channel_count     = 1,
        frames_per_second = 25_000,
        duration_frames   = 1_000,
        start_timestamp   = 0,
        tick_rate_hz      = 25_000,
        name_prefix       = "test",
    )


@pytest.mark.parametrize(
    ("speed", "expected_frame_count"),
    ((0.25, 25), (0.5, 50), (0.75, 75), (1.0, 100), (1.5, 150), (4.0, 400)),
)
def test_frames_for_tick_preserves_fractional_speed(speed: float, expected_frame_count: int) -> None:
    """Playback advances at the configured average speed when a tick is one frame."""
    worker = _make_worker()
    worker._speed = speed

    frame_counts = [worker._frames_for_tick() for _ in range(100)]

    assert sum(frame_counts) == expected_frame_count


def test_frames_for_tick_emits_no_frame_on_some_ticks_below_one_x() -> None:
    """Sub-1× playback waits between frames instead of repeating frames at 1×."""
    worker = _make_worker()
    worker._speed = 0.25

    frame_counts = [worker._frames_for_tick() for _ in range(4)]

    assert frame_counts == [0, 0, 0, 1]


@pytest.mark.parametrize("speed", (0.25, 0.5, 0.75, 1, 1.5, 4))
def test_batched_clock_preserves_playback_speed(speed: float) -> None:
    worker = PlaybackProducerWorker("unused.h5", 1, 25_000, 25_000, 0, DEFAULT_PLAYBACK_TICK_RATE_HZ, "test")
    worker._speed = speed
    assert sum(worker._frames_for_tick() for _ in range(DEFAULT_PLAYBACK_TICK_RATE_HZ)) == 25_000 * speed


@pytest.mark.parametrize(("relative", "snippets", "samples", "speed"), (
    (True, True, True, 0.25), (False, True, True, 4), (False, False, True, 1), (True, True, False, 1),
))
def test_playback_drains_boundaries_and_acknowledges_paused_seek(tmp_path: Path, relative: bool,
                                                               snippets: bool, samples: bool, speed: float) -> None:
    """Real producer/reader integration covers short files and partial final batches."""
    path, recorded_frames = write_recording(tmp_path, relative=relative, snippets=snippets, samples=samples)
    producer = PlaybackProducer(path, 2, 25_000, DURATION, START)
    chunks, resets, timings = [], [], []
    producer.start()
    try:
        buffer = producer.buffer
        assert buffer is not None
        live = SubprocessLiveReader(
            BufferReader(buffer, 25_000, 2, uV_per_sample_unit=0.195),
            lambda ts, frames, spikes, stims, events: chunks.append((ts, frames, spikes, stims, events)),
            resets.append,
            on_timing_changed=lambda fps, paused: timings.append((fps, paused)),
        )
        producer.set_speed(speed)
        started = time.monotonic()
        producer.set_paused(False)

        async def drain():
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                await live._do_broadcast()
                if producer.is_paused and live._next_read_ts == START + DURATION:
                    return
                await asyncio.sleep(0.01)
            pytest.fail("Playback did not drain to EOF")

        asyncio.run(drain())
        # Leave scheduler tolerance while catching playback that runs at twice the declared rate.
        assert time.monotonic() - started >= 0.8 * DURATION / (25_000 * speed)
        expected_frames = recorded_frames if samples else np.zeros_like(recorded_frames)
        np.testing.assert_array_equal(np.concatenate([chunk[1] for chunk in chunks]), expected_frames)
        spikes = [spike for chunk in chunks for spike in chunk[2]]
        assert [spike.timestamp for spike in spikes] == [START, START + 500, START + DURATION - 1]
        for spike in spikes:
            np.testing.assert_array_equal(spike.samples, WAVEFORM if snippets else np.zeros(75, np.float32))
        assert [stim.timestamp for chunk in chunks for stim in chunk[3]] == [START, START + 700, START + DURATION]
        assert [event.timestamp for chunk in chunks for event in chunk[4]] == [
            START, START + 600, START + DURATION - 1, START + DURATION,
        ]
        assert timings[-1] == (round(25_000 * speed), True)
        assert resets == []  # Pausing does not discard already queued browser events.

        producer.seek_to(START + 500)
        deadline = time.monotonic() + 5
        while buffer.playback_applied_seek_sequence != buffer.playback_seek_sequence:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        asyncio.run(live._do_broadcast())
        assert resets == [True]
        assert live._next_read_ts == START + 500
        assert producer.is_paused
        chunks.clear()
        producer.set_paused(False)
        asyncio.run(drain())
        assert [spike.timestamp for chunk in chunks for spike in chunk[2]] == [START + 500, START + DURATION - 1]
    finally:
        producer.stop()
