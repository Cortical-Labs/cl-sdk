import numpy as np
import pytest

import cl
from cl import sim
from cl._sim._data_buffer import DEFAULT_BUFFER_SIZE_FRAMES


@pytest.fixture
def deterministic_source():
    sim.set_simulator_data_source("tests.cl.custom_data_source:make_source", config={"sample_offset": 11})
    try:
        yield
    finally:
        sim.clear_simulator_data_source()


@pytest.mark.parametrize("accelerated", [False, True])
@pytest.mark.parametrize("read_from", ["present", "present_default", "near_past", "oldest_retained"])
def test_read_streams_beyond_ring_capacity(monkeypatch, deterministic_source, accelerated, read_from):
    monkeypatch.setenv("CL_SDK_ACCELERATED_TIME", str(int(accelerated)))
    frame_count = DEFAULT_BUFFER_SIZE_FRAMES + 1_250

    with cl.open() as neurons:
        if read_from in ("near_past", "oldest_retained"):
            warmup = DEFAULT_BUFFER_SIZE_FRAMES if read_from == "oldest_retained" else 1_000
            neurons.read(warmup, 0)
        now = neurons.timestamp()
        from_timestamp = now
        if read_from == "near_past":
            from_timestamp -= 1_000
        elif read_from == "oldest_retained":
            from_timestamp -= DEFAULT_BUFFER_SIZE_FRAMES - 500

        if read_from == "present_default":
            frames = neurons.read(frame_count)
            from_timestamp = neurons._read_timestamp // 2 - frame_count
        else:
            frames = neurons.read(frame_count, from_timestamp)
        assert frames.shape == (frame_count, 64)
        assert frames.dtype == np.int16
        np.testing.assert_array_equal(
            frames[:, 0], np.arange(from_timestamp, from_timestamp + frame_count, dtype=np.int64) % 32_000
        )
        np.testing.assert_array_equal(frames[:, 1], np.full(frame_count, 11, dtype=np.int16))
        assert neurons.timestamp() >= from_timestamp + frame_count


@pytest.mark.parametrize("accelerated", [False, True])
def test_large_read_analysis_keeps_early_events(monkeypatch, deterministic_source, accelerated):
    monkeypatch.setenv("CL_SDK_ACCELERATED_TIME", str(int(accelerated)))
    with cl.open() as neurons:
        neurons.stim(6, cl.StimDesign(160, -1.0, 160, 1.0), cl.BurstDesign(60, 10))
        first_stim = neurons._stim_queue.get_stims_in_range(0, 25_000)[0][0]
        frame_count = DEFAULT_BUFFER_SIZE_FRAMES + 1_250
        analysis = neurons.read(frame_count, 0, analysis=True)

        assert analysis.start_timestamp == 0
        assert analysis.stop_timestamp == frame_count
        assert [(spike.timestamp, spike.channel) for spike in analysis.spikes] == [(125, 3)]
        assert [(stim.timestamp, stim.channel) for stim in analysis.stims] == [
            (timestamp // 2, 6) for timestamp in range(first_stim, frame_count * 2, 5_000)
        ]


def test_read_rejects_start_outside_retention(monkeypatch, deterministic_source):
    monkeypatch.setenv("CL_SDK_ACCELERATED_TIME", "1")
    with cl.open() as neurons:
        neurons.read(DEFAULT_BUFFER_SIZE_FRAMES + 1_000, 0)
        too_old = neurons.timestamp() - DEFAULT_BUFFER_SIZE_FRAMES - 1
        with pytest.raises(Exception, match="past timestamp.*exceeds buffer capacity"):
            neurons.read(DEFAULT_BUFFER_SIZE_FRAMES + 1, too_old)
