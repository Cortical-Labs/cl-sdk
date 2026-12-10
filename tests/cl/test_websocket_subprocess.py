"""Tests for simulator WebSocket data framing."""
from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

import cl.visualisation

from cl._sim.visualisation._websocket_subprocess import (
    SubprocessLiveReader,
    SubprocessWebSocketServer,
)


class _FakeReader:
    """Provide the reader interface used by overview framing."""

    def get_frames_per_second(self) -> int:
        """Return the recording rate."""
        return 25_000

    def get_channel_count(self) -> int:
        """Return the channel count."""
        return 1


class _FakeClient:
    """Capture overview binary messages."""

    is_open = True

    def __init__(self) -> None:
        self.text_messages: list[str] = []
        self.binary_messages: list[bytes] = []
        self.messages: list[str | bytes] = []

    async def send_text(self, data: str) -> bool:
        """Capture a text message."""
        self.text_messages.append(data)
        self.messages.append(data)
        return True

    async def send_binary(self, data: bytes) -> bool:
        """Capture a binary message."""
        self.binary_messages.append(data)
        self.messages.append(data)
        return True


def test_overview_framing_preserves_fractional_chunks() -> None:
    """Overview framing carries incomplete 5 ms chunks into the next read."""
    server = SubprocessWebSocketServer(
        reader    = _FakeReader(),
        port      = 0,
        serve_vis = False,
    )
    client = _FakeClient()
    server._overview_clients = {client}

    frame_start = 0
    for frame_count in (312, 312, 312):
        frame_end = frame_start + frame_count
        frames = np.arange(frame_start, frame_end, dtype=np.int16).reshape(-1, 1)
        asyncio.run(server._broadcast_overview(frame_start, frames, [], []))
        frame_start = frame_end

    samples_per_message = [len(message) // (1 * 3 * 2) for message in client.binary_messages]

    assert samples_per_message == [2, 2, 3]
    assert server._overview_pending_frames is not None
    assert len(server._overview_pending_frames) == 61


def test_live_reader_preserves_fractional_read_size() -> None:
    """Live reads alternate adjacent integer sizes instead of truncating speed."""
    reader = SubprocessLiveReader(_FakeReader(), lambda *_: None)
    reader._visual_speed = 0.25

    read_sizes = []
    for _ in range(2):
        read_size, fractional_frames = reader._scaled_read_size()
        read_sizes.append(read_size)
        reader._fractional_read_frames = fractional_frames

    assert read_sizes == [312, 313]


def test_timing_update_notifies_overview_without_reset() -> None:
    """A speed change reaches overview clients as a status message."""
    server = SubprocessWebSocketServer(
        reader    = _FakeReader(),
        port      = 0,
        serve_vis = False,
    )
    client = _FakeClient()
    server._overview_clients = {client}
    server._live_streaming_clients = set()
    server._reader.get_playback_speed = lambda: 0.25
    server._reader.get_is_paused = lambda: False
    server._live_reader = type(
        "FakeLiveReader",
        (),
        {"get_channel_stats": lambda _: ([0.0], [1.0])},
    )()

    asyncio.run(server._broadcast_timing_update(6_250, False))

    assert len(client.text_messages) == 1
    assert json.loads(client.text_messages[0]) == {
        "status": "status",
        "channel_mean": [0.0],
        "channel_stddev": [1.0],
        "playback_speed": 0.25,
        "is_paused": False,
    }


def test_paused_seek_reset_completes_before_new_frames() -> None:
    """A seek reset carries the frozen position and reaches the browser before new data."""
    reader = _FakeReader()
    reader.playback_end_timestamp = 20_000
    reader.playback_applied_seek_sequence = 1
    reader.stim_write_timestamp = 11_250
    reader.start_timestamp = lambda: 10_000
    reader.timestamp = lambda: 11_250
    reader.get_playback_speed = lambda: 1.0
    reader.get_is_paused = lambda: True
    reader.read = lambda count, _: np.zeros((count, 1), np.int16)
    reader.read_spikes = lambda *_: []
    reader.read_stims = lambda *_: []
    reader.read_datastream_events = lambda *_: []
    server = SubprocessWebSocketServer(reader=reader, port=0, serve_vis=False)
    client = _FakeClient()
    server._overview_clients = set()
    server._live_streaming_clients = {client}
    observed = []

    async def capture_frames(*_):
        observed.extend(json.loads(message) for message in client.text_messages)
        observed.append("frames")

    live = SubprocessLiveReader(reader, capture_frames, server._on_seek_detected,
                                on_timing_changed=server._on_timing_changed)
    server._live_reader = live
    asyncio.run(live._do_broadcast())

    assert observed == [
        {"status": "reset", "frames_per_second": 25_000, "reset_visualiser": True,
         "is_paused": True, "timestamp": 11_250},
        {"status": "timing", "frames_per_second": 25_000, "is_paused": True, "timestamp": 11_250},
        "frames",
    ]


def _make_playback_stats_server(channel_count: int = 1):
    reader = _FakeReader()
    reader.playback_end_timestamp = 1_000_000
    reader.get_channel_count = lambda: channel_count
    reader.get_playback_speed = lambda: 1.0
    reader.get_is_paused = lambda: False
    reader.read_spikes = lambda *_: []
    reader.read_stims = lambda *_: []
    reader.read_datastream_events = lambda *_: []
    server = SubprocessWebSocketServer(reader=reader, port=0, serve_vis=False)
    client = _FakeClient()
    server._overview_clients = {client}
    app_client = _FakeClient()
    server._live_streaming_clients = {app_client}
    live = SubprocessLiveReader(reader, server._on_new_frames, on_new_second=server._on_new_second,
                                on_initial_stats=server._on_initial_stats)
    live._stim_read_ts = 0
    server._live_reader = live
    return live, client, app_client


def test_playback_stats_recover_from_startup_transient() -> None:
    """Old startup noise must stop vetoing baseline updates once the signal settles."""
    live, _, _ = _make_playback_stats_server()

    async def publish():
        noisy = np.tile(np.array([-6_000, 6_000], np.int16), 12_500).reshape(-1, 1)
        await live._publish_window(0, noisy, None)
        for timestamp in range(25_000, 75_000, 1_250):
            await live._publish_window(timestamp, np.full((1_250, 1), 1_200, np.int16), None)

    asyncio.run(publish())
    mean, stddev = live.get_channel_stats()
    assert mean == [1_200.0]
    assert stddev == [0.0]


def test_channel_stats_use_recent_frames_across_batches_and_reset() -> None:
    """Variable batch sizes and seeks retain statistics for the most recent recording second."""
    live, _, _ = _make_playback_stats_server()

    async def publish():
        timestamp = 0
        for chunks in (
            ((13_579, -300), (15_005, 700), (312, 250), (313, 400), (50_001, -100)),
            ((12_501, 900), (15_005, 100), (3_003, -500)),
        ):
            live.reset_stats()
            history = np.empty((0, 1), np.int16)
            for count, value in chunks:
                frames = np.full((count, 1), value, np.int16)
                await live._publish_window(timestamp, frames, None)
                timestamp += count
                history = np.concatenate((history, frames))[-25_000:]
                mean, stddev = live.get_channel_stats()
                np.testing.assert_allclose(mean, history.mean(axis=0))
                np.testing.assert_allclose(stddev, history.std(axis=0), atol=1e-8)

    asyncio.run(publish())


def test_playback_sends_initial_and_periodic_statistics_before_frames() -> None:
    """Baseline candidates see their status before the corresponding acquisition batch."""
    live, client, app_client = _make_playback_stats_server()

    async def publish():
        for timestamp in range(0, 25_000, 1_250):
            await live._publish_window(timestamp, np.full((1_250, 1), 1_200, np.int16), None)

    asyncio.run(publish())
    assert isinstance(client.messages[0], str)
    assert isinstance(client.messages[1], bytes)
    assert isinstance(client.messages[-2], str)
    assert isinstance(client.messages[-1], bytes)
    assert len(client.text_messages) == 2
    for expected_status, message in zip(("reset", "status"), client.text_messages, strict=True):
        status = json.loads(message)
        assert status["status"] == expected_status
        assert status["channel_mean"] == [1_200.0]
        assert status["channel_stddev"] == [0.0]
    assert app_client.messages == []  # Initial calibration must not reset custom application state.


@pytest.mark.parametrize("noisy", (False, True))
def test_playback_activity_baseline_recovers_without_reload(tmp_path: Path, noisy: bool) -> None:
    """Restart playback with quiet and noisy channels through both browser rendering paths."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to execute the activity visualiser")
    live, client, _ = _make_playback_stats_server(channel_count=64)
    trace = []

    async def publish():
        for baseline in (1_200, -1_200):
            live.reset_stats()
            trace.append({"text": json.dumps({"status": "reset", "analysisMs": 5, "channel_mean": [0] * 64,
                                             "channel_stddev": [1] * 64, "playback_speed": 1, "is_paused": False})})
            first_message = len(client.messages)
            means = baseline + np.arange(64, dtype=np.int16) * 20
            for timestamp in range(0, 100_000, 1_250):
                frames = np.broadcast_to(means, (1_250, 64)).copy()
                if noisy:
                    # Alternate quiet channels with channels above the adaptive variance threshold.
                    frames[::2, 1::2] -= 80
                    frames[1::2, 1::2] += 80
                elif timestamp == 0:
                    frames[::2] = -6_000
                    frames[1::2] = 6_000
                await live._publish_window(timestamp, frames, None)
            trace.extend({"text": message} if isinstance(message, str)
                         else {"binary": base64.b64encode(message).decode("ascii")}
                         for message in client.messages[first_message:])

    asyncio.run(publish())
    trace_path = tmp_path / "overview.json"
    trace_path.write_text(json.dumps(trace), encoding="utf-8")
    module = Path(cl.visualisation.__file__).resolve().parent / "web" / "js" / "mea" / "analysis.mjs"
    script = Path(__file__).with_name("activity_baseline_test.cjs")
    result = subprocess.run([node, str(script), str(module), str(trace_path)],
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stdout + result.stderr
