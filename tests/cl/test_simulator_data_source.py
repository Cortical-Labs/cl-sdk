import time
from pathlib import Path

import numpy as np
import pytest

import cl
from cl import sim
from cl.sim._data_source import DEFAULT_UV_PER_SAMPLE_UNIT, RandomDataSource
from cl.util import RecordingView
from tests.cl.custom_data_source import make_deterministic_raw_spike_source, make_source

SOURCE_METADATA = sim.SimulatorDataSourceMetadata(
    channel_count      = 64,
    frames_per_second  = 25_000,
    uV_per_sample_unit = 0.195,
    start_timestamp    = 0,
)
SOURCE_METADATA_JSON = (
    '{"channel_count":64,"frames_per_second":25000,'
    '"uV_per_sample_unit":0.195,"start_timestamp":0}'
)

def test_random_spike_waveform_uses_hardware_units():
    """Synthetic spikes follow hardware's baseline subtraction and raw-sample-to-µV conversion."""
    source = RandomDataSource(sample_mean=100, random_seed=1, amplify_spikes=False)
    raw = np.full((100, 64), 100, dtype=np.int16)
    raw[30, 1] = 500

    spike = source._spike_from_candidate(raw, 0, 30, 1)

    assert spike is not None
    _, channel, samples = spike
    assert channel == 1
    assert samples.dtype == np.float32
    assert samples[25] == pytest.approx(78.0)
    np.testing.assert_array_equal(np.delete(samples, 25), np.zeros(74, np.float32))

def test_custom_simulator_data_source_read_and_analysis(monkeypatch):
    monkeypatch.setenv("CL_SDK_ACCELERATED_TIME", "1")
    sim.set_simulator_data_source(
        "tests.cl.custom_data_source:make_source",
        config   = {"spike_channel": 5, "sample_offset": 11},
        metadata = SOURCE_METADATA,
    )

    try:
        with cl.open() as neurons:
            frames = neurons.read(150, 0)
            assert frames.shape == (150, 64)
            np.testing.assert_array_equal(frames[:, 0], np.arange(150, dtype=np.int16))
            np.testing.assert_array_equal(frames[:, 1], np.full(150, 11, dtype=np.int16))

            analysis = neurons.read(150, 0, analysis=True)
            assert len(analysis.spikes) == 1
            assert analysis.spikes[0].timestamp == 125
            assert analysis.spikes[0].channel == 5
    finally:
        sim.clear_simulator_data_source()


@pytest.mark.parametrize("accelerated_time", ["0", "1"])
def test_analysis_spike_samples_load_from_future_raw_frames(monkeypatch, accelerated_time):
    """
    Test that analysis spikes load waveform samples only when they are accessed.

    The test runs in both real-time and accelerated-time producer modes and proceeds
    as follows:

    1. Configure a 25 kHz source that emits deterministic raw frames and one spike
       at timestamp 125 without supplying waveform samples with the spike event.
    2. Read analysis through timestamp 126 and verify that the spike metadata is
       available without requiring a future waveform window.
    3. Access ``spike.samples`` and verify that the SDK reads the future frames
       required for the 75-sample window spanning timestamps 100 through 174.
    4. Verify the returned samples are centred and converted using the configured
       microvolts-per-sample value.
    """
    monkeypatch.setenv("CL_SDK_ACCELERATED_TIME", accelerated_time)
    sim.set_simulator_data_source(
        "tests.cl.custom_data_source:make_deterministic_raw_spike_source",
        metadata=SOURCE_METADATA,
    )

    try:
        with cl.open() as neurons:
            analysis = neurons.read(126, 0, analysis=True)

            assert len(analysis.spikes) == 1
            spike = analysis.spikes[0]
            assert spike.timestamp == 125
            assert spike.channel == 5
            if accelerated_time == "1":
                assert neurons.timestamp() == analysis.stop_timestamp
            else:
                assert neurons.timestamp() >= analysis.stop_timestamp

            expected_raw_samples = np.arange(100, 175, dtype=np.float32)
            expected_samples     = (
                (expected_raw_samples - expected_raw_samples.mean()) * DEFAULT_UV_PER_SAMPLE_UNIT
            )
            np.testing.assert_allclose(spike.samples, expected_samples)
            assert spike.samples.shape == (75,)
            assert spike.channel_mean_sample == expected_raw_samples.mean()
            assert neurons.timestamp() >= 175
    finally:
        sim.clear_simulator_data_source()


def test_realtime_adaptive_read_seeks_to_requested_timestamp(monkeypatch):
    """Real-time reads return the exact frame range across adaptive batch boundaries."""
    monkeypatch.setenv("CL_SDK_ACCELERATED_TIME", "0")
    sim.set_simulator_data_source(
        "tests.cl.custom_data_source:make_source",
        config   = {},
        metadata = SOURCE_METADATA,
    )

    try:
        with cl.open() as neurons:
            assert neurons._shared_buffer is not None

            for frame_count in [13, 239, 250, 251, 500]:
                from_timestamp = neurons.timestamp() + 2_500 # Small offset allows expected to be deterministic
                to_timestamp   = from_timestamp + frame_count
                start_time     = time.monotonic()
                frames         = neurons.read(frame_count, from_timestamp)
                elapsed_seconds = time.monotonic() - start_time

                assert neurons._shared_buffer.requested_timestamp == to_timestamp
                assert neurons.timestamp() >= to_timestamp
                assert elapsed_seconds < 1.0
                np.testing.assert_array_equal(
                    frames[:, 0],
                    np.arange(from_timestamp, to_timestamp, dtype=np.int64) % 32_000,
                )
    finally:
        sim.clear_simulator_data_source()


def test_realtime_adaptive_closed_loop_seeks_to_tick_timestamp(monkeypatch):
    """Real-time loops return exact tick frames across adaptive batch boundaries."""
    monkeypatch.setenv("CL_SDK_ACCELERATED_TIME", "0")
    sim.set_simulator_data_source(
        "tests.cl.custom_data_source:make_source",
        config   = {},
        metadata = SOURCE_METADATA,
    )

    try:
        with cl.open() as neurons:
            assert neurons._shared_buffer is not None

            for ticks_per_second in [13, 239, 1_000, 25_000]:
                frames_per_tick = SOURCE_METADATA.frames_per_second // ticks_per_second
                n_ticks         = 0

                for tick in neurons.loop(
                    ticks_per_second = ticks_per_second,
                    stop_after_ticks = 2,
                ):
                    n_ticks += 1
                    assert tick.frames.shape == (frames_per_tick, SOURCE_METADATA.channel_count)
                    np.testing.assert_array_equal(
                        tick.frames[:, 0],
                        np.arange(
                            tick.analysis.start_timestamp,
                            tick.analysis.stop_timestamp,
                            dtype=np.int64,
                        ) % 32_000,
                    )
                    assert neurons._shared_buffer.requested_timestamp >= tick.analysis.stop_timestamp

                assert n_ticks == 2
    finally:
        sim.clear_simulator_data_source()


def test_custom_simulator_data_source_accepts_importable_callable(monkeypatch):
    monkeypatch.setenv("CL_SDK_ACCELERATED_TIME", "1")
    sim.set_simulator_data_source(
        make_source,
        config   = {"sample_offset": 7},
        metadata = SOURCE_METADATA,
    )

    try:
        with cl.open() as neurons:
            frames = neurons.read(5, 10)
            np.testing.assert_array_equal(frames[:, 0], np.arange(10, 15, dtype=np.int16))
            np.testing.assert_array_equal(frames[:, 1], np.full(5, 7, dtype=np.int16))
    finally:
        sim.clear_simulator_data_source()

def test_custom_simulator_data_source_env(monkeypatch):
    sim.clear_simulator_data_source()
    monkeypatch.setenv("CL_SDK_ACCELERATED_TIME", "1")
    monkeypatch.setenv("CL_SDK_DATA_SOURCE", "tests.cl.custom_data_source:make_source")
    monkeypatch.setenv("CL_SDK_DATA_SOURCE_CONFIG", '{"sample_offset": 13}')
    monkeypatch.setenv("CL_SDK_DATA_SOURCE_METADATA", SOURCE_METADATA_JSON)

    with cl.open() as neurons:
        frames = neurons.read(4, 20)
        np.testing.assert_array_equal(frames[:, 0], np.arange(20, 24, dtype=np.int16))
        np.testing.assert_array_equal(frames[:, 1], np.full(4, 13, dtype=np.int16))

def test_custom_simulator_data_source_receives_stims(monkeypatch):
    sim.clear_simulator_data_source()
    monkeypatch.setenv("CL_SDK_ACCELERATED_TIME", "1")
    sim.set_simulator_data_source(
        "tests.cl.custom_data_source:make_stim_aware_source",
        metadata=SOURCE_METADATA,
    )

    try:
        with cl.open() as neurons:
            stim_design = cl.StimDesign(80, -0.5, 120, 0.75)
            neurons.stim(6, stim_design, cl.BurstDesign(2, 100))

            frames = neurons.read(300, 0)
            active_indices = np.flatnonzero(frames[:, 3])
            assert active_indices.size > 0
            first_stim = int(active_indices[0])
            second_stim = int(np.flatnonzero(frames[:, 3] == 2)[0])

            assert first_stim < 10
            assert 240 <= second_stim <= 260
            np.testing.assert_array_equal(
                frames[:first_stim, 3],
                np.zeros(first_stim, dtype=np.int16),
            )
            np.testing.assert_array_equal(
                frames[first_stim:second_stim, 3],
                np.ones(second_stim - first_stim, dtype=np.int16),
            )
            np.testing.assert_array_equal(
                frames[second_stim:, 3],
                np.full(300 - second_stim, 2, dtype=np.int16),
            )
            np.testing.assert_array_equal(frames[first_stim:, 4], np.full(300 - first_stim, 6, dtype=np.int16))
            np.testing.assert_array_equal(frames[first_stim:, 5], np.full(300 - first_stim, 2, dtype=np.int16))
            np.testing.assert_array_equal(frames[first_stim:, 6], np.full(300 - first_stim, 200, dtype=np.int16))
            np.testing.assert_array_equal(frames[first_stim:, 7], np.full(300 - first_stim, -500, dtype=np.int16))
            np.testing.assert_array_equal(frames[first_stim:, 8], np.full(300 - first_stim, 750, dtype=np.int16))
    finally:
        sim.clear_simulator_data_source()

def test_live_simulator_data_source_push_adapter(monkeypatch):
    sim.clear_simulator_data_source()
    monkeypatch.setenv("CL_SDK_ACCELERATED_TIME", "0")
    sim.set_simulator_data_source(
        "tests.cl.custom_data_source:make_live_source",
        config={"sample_offset": 17},
    )

    try:
        with cl.open() as neurons:
            frames = neurons.read(20, 0)
            np.testing.assert_array_equal(frames[:, 0], np.arange(20, dtype=np.int16))
            np.testing.assert_array_equal(frames[:, 2], np.full(20, 17, dtype=np.int16))

            analysis = neurons.read(20, 0, analysis=True)
            assert [spike.timestamp for spike in analysis.spikes] == [1, 6, 11, 16]
            assert [spike.channel for spike in analysis.spikes] == [6, 6, 6, 6]
    finally:
        sim.clear_simulator_data_source()

def _report_latency_stats(pytestconfig, latencies_frames: list[int]) -> None:
    if pytestconfig.getoption("verbose", 0) <= 0:
        return
    latencies_ms = [
        frames * 1000 / SOURCE_METADATA.frames_per_second
        for frames in latencies_frames
    ]
    message = (
        "stim_to_spike_latency_ms: "
        f"count={len(latencies_ms)} "
        f"min={min(latencies_ms):.3f} "
        f"avg={sum(latencies_ms) / len(latencies_ms):.3f} "
        f"max={max(latencies_ms):.3f} "
        f"frames={latencies_frames}"
    )
    reporter = pytestconfig.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line(message)
    else:
        print(message)


def test_realtime_custom_data_source_stim_to_spike_latency_under_5ms(monkeypatch, pytestconfig):
    sim.clear_simulator_data_source()
    monkeypatch.setenv("CL_SDK_ACCELERATED_TIME", "0")
    sim.set_simulator_data_source(
        "tests.cl.custom_data_source:make_reactive_live_source",
        config={"batch_frames": 5, "max_buffer_frames": 64},
    )

    latencies_frames: list[int] = []
    channels = set(range(64)) - {0, 4, 7, 56, 63}  # all valid stim channels

    try:
        with cl.open() as neurons:
            stim_design = cl.StimDesign(80, -0.5, 120, 0.75)
            for channel in channels:
                read_from = neurons.timestamp()
                neurons.stim(channel, stim_design)
                analysis = neurons.read(300, read_from, analysis=True)

                stims = [stim for stim in analysis.stims if stim.channel == channel]
                spikes = [spike for spike in analysis.spikes if spike.channel == channel]
                assert stims, f"No stim returned for channel {channel}"
                assert spikes, f"No reactive spike returned for channel {channel}"

                stim_ts = stims[0].timestamp
                matching_spikes = [
                    spike for spike in spikes if spike.timestamp >= stim_ts
                ]
                assert matching_spikes, f"No post-stim spike returned for channel {channel}"

                spike_ts = matching_spikes[0].timestamp
                latencies_frames.append(spike_ts - stim_ts)
    finally:
        sim.clear_simulator_data_source()

    _report_latency_stats(pytestconfig, latencies_frames)
    max_latency_ms = max(latencies_frames) * 1000 / SOURCE_METADATA.frames_per_second
    assert max_latency_ms < 5.0

@pytest.mark.timeout(15)
@pytest.mark.parametrize("accelerated", ["0", "1"])
def test_erroring_data_source_crashes_main_with_stack_trace(monkeypatch, capfd, accelerated):
    """
    An exception in the producer subprocess must crash the waiting main process
    (not hang, not TimeoutError), with the child's full stack trace on stderr.
    """
    sim.clear_simulator_data_source()
    monkeypatch.setenv("CL_SDK_ACCELERATED_TIME", accelerated)
    sim.set_simulator_data_source(
        "tests.cl.custom_data_source:make_raising_source",
        metadata = SOURCE_METADATA,
    )

    try:
        with pytest.raises(RuntimeError):
            with cl.open() as neurons:
                for _ in neurons.loop(100, stop_after_ticks=5):
                    pass

        captured = capfd.readouterr()
        combined = captured.out + captured.err
        assert "Traceback (most recent call last)" in combined
        assert "ToySourceError: data source error" in combined
        assert "custom_data_source.py" in combined
    finally:
        sim.clear_simulator_data_source()

@pytest.mark.parametrize("accelerated", ["0", "1"])
def test_slow_data_source_stim_spike_datastream_recording_accuracy(monkeypatch, tmp_path, accelerated):
    """
    A slow data source must not raise, must deliver stims with the exact
    timestamp, must process stims within one data source read batch, and must leave
    stim/spike/data-stream/recording content exact -- in both modes.
    """
    from cl._sim._data_buffer import DEFAULT_FRAMES_PER_SECOND
    from cl.neurons import _MINIMUM_LEAD_TIME_US, _FRAME_TIME_US, _INTERNAL_RATE_MULTIPLIER

    PRODUCER_TICK_RATE = DEFAULT_FRAMES_PER_SECOND

    stim_channel            = 6
    stim_iteration          = 10
    stim_design             = cl.StimDesign(80, -0.5, 120, 0.75)
    ds_iterations           = [5, 15, 25]  # Append a data-stream event during these ticks
    ticks_per_second        = 90
    stop_after_ticks        = 30

    sim.clear_simulator_data_source()
    monkeypatch.setenv("CL_SDK_ACCELERATED_TIME", accelerated)
    spike_period      = 2500
    spike_channel     = 5

    delay_multipler = 10
    if accelerated == "0":
        # multiple of the real-time data producer rate as data is read in mini-batches
        source_delay_secs = delay_multipler / PRODUCER_TICK_RATE
    else:
        # multiple of the tick rate, since entire tick is read as a batch
        source_delay_secs = delay_multipler / ticks_per_second

    sim.set_simulator_data_source(
        "tests.cl.custom_data_source:make_slow_stim_aware_source",
        config   = {"read_delay_seconds": source_delay_secs, "spike_period": spike_period, "spike_channel": spike_channel},
        metadata = SOURCE_METADATA,
    )

    # Calculate the maximum stim usage delay to a slow data source
    # which is one batch in real-time or 0 frames otherwise
    max_batch_delay_frames = 0
    if accelerated == "0":
        batch_frames             = DEFAULT_FRAMES_PER_SECOND // PRODUCER_TICK_RATE
        max_tick_boundary_offset = 0
        if (DEFAULT_FRAMES_PER_SECOND // ticks_per_second) % batch_frames != 0:
            # Account for arbitrary tick rate that don't cleanly land on batch boundary
            max_tick_boundary_offset = batch_frames - 1
        max_batch_delay_frames   = max_tick_boundary_offset + batch_frames

    try:
        with cl.open() as neurons:
            neurons._elapsed_frames = 0
            recording   = neurons.record(file_location=str(tmp_path))
            start       = recording.start_timestamp
            data_stream = neurons.create_data_stream(name="events", attributes={})

            tick_count        = 0
            stim_delivered_ts = None    # Timestamp stim was delivered
            stim_usable_ts    = None    # Timestamp stim was usable by the data source
            stim_received_ts  = None    # Timestamp of stim as seen by the data source
            ds_expected_keys  = []

            for tick in neurons.loop(ticks_per_second=ticks_per_second, stop_after_ticks=stop_after_ticks):
                tick_count += 1
                tick_ts     = tick.analysis.start_timestamp

                if tick.iteration == stim_iteration:
                    neurons.stim(stim_channel, stim_design)

                if tick.iteration in ds_iterations:
                    data_stream.append(tick_ts, {"iteration": tick.iteration})
                    ds_expected_keys.append(tick_ts - start)

                if stim_delivered_ts is None:
                    stim_matches = [s for s in tick.analysis.stims if s.channel == stim_channel]
                    if stim_matches:
                        stim_delivered_ts = stim_matches[0].timestamp

                if stim_usable_ts is None:
                    active_indices = np.flatnonzero(tick.frames[:, 9])
                    if active_indices.size:
                        frame_index      = int(active_indices[0])
                        stim_usable_ts   = tick_ts + frame_index
                        stim_received_ts = int(tick.frames[frame_index, 9])

            recording.stop()
            recording.wait_until_stopped()
            path = Path(recording.file["path"])

        # A slow-but-healthy source must not raise and the loop runs to completion
        assert tick_count == stop_after_ticks
        assert stim_delivered_ts is not None, "stim was never delivered"
        assert stim_usable_ts is not None,    "stim was not usable by the data source"

        # Delivery: the source received the exact correct timestamp via on_stim(),
        # in both modes -- independent of it gets presented to the data source
        assert stim_received_ts == stim_delivered_ts

        # Usage: at most one batch of delay, never early, in either mode
        delay_frames = stim_usable_ts - stim_delivered_ts
        assert 0 <= delay_frames <= max_batch_delay_frames

        # Correctness: everything else is exact, regardless of the delay above
        with RecordingView(str(path)) as recording:
            attrs           = recording.attributes
            start_ts        = attrs["start_timestamp"]
            duration_frames = attrs["duration_frames"]

            assert recording.samples is not None
            assert recording.samples.shape[0] == duration_frames

            assert recording.spikes is not None
            spike_timestamps = sorted(int(s["timestamp"]) + start_ts for s in recording.spikes)
            spike_channels   = {int(s["channel"]) for s in recording.spikes}
            assert len(spike_timestamps) >= 2, "expected multiple periodic spikes"
            assert spike_channels == {spike_channel}
            assert all(spike_ts % spike_period == 0 for spike_ts in spike_timestamps)
            assert all(b - a == spike_period for a, b in zip(spike_timestamps, spike_timestamps[1:]))

            assert recording.stims is not None
            stim_rows = [(int(s["timestamp"]), int(s["channel"])) for s in recording.stims]
            assert stim_rows == [(stim_delivered_ts - start_ts, stim_channel)]

            assert recording.data_streams is not None
            assert "events" in recording.data_streams
            assert list(recording.data_streams["events"].keys()) == ds_expected_keys
    finally:
        sim.clear_simulator_data_source()

def test_live_simulator_data_source_rejects_accelerated_mode(monkeypatch):
    sim.clear_simulator_data_source()
    monkeypatch.setenv("CL_SDK_ACCELERATED_TIME", "1")
    sim.set_simulator_data_source("tests.cl.custom_data_source:make_live_source")

    try:
        with pytest.raises(ValueError, match="does not support accelerated time"):
            with cl.open():
                pass
    finally:
        sim.clear_simulator_data_source()
