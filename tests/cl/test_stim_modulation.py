import math
from bisect import bisect_right

import pytest

import cl


@pytest.mark.parametrize("accelerated,duration_s", [(True, 30), (False, 7)])
def test_modulated_stim_markers_preserve_burst_intervals(monkeypatch, accelerated, duration_s):
    monkeypatch.setenv("CL_SDK_ACCELERATED_TIME", str(int(accelerated)))
    channels = cl.ChannelSet(1, 2, 9, 10)
    design   = cl.StimDesign(160, -1.0, 160, 1.0)
    updates  = []
    written  = []
    analysed = []

    with cl.open() as neurons:
        original_write = neurons._shared_buffer.write_stims

        def capture_stims(records):
            written.extend((record.timestamp, record.channel) for record in records)
            return original_write(records)

        monkeypatch.setattr(neurons._shared_buffer, "write_stims", capture_stims)
        for tick in neurons.loop(ticks_per_second=50, stop_after_seconds=duration_s):
            analysed.extend((stim.timestamp, stim.channel) for stim in tick.analysis.stims)
            frequency = 18 * (-math.cos(2 * math.pi * 0.1 * tick.iteration / 50) + 1) + 4
            burst = cl.BurstDesign(100, frequency)
            updates.append((neurons._stim_command_timestamp(), burst._burst_interval_us // 20))
            neurons.interrupt_then_stim(channels, design, burst)

        # The interval after each pulse completes before the latest frequency
        # update takes effect. Derive expected pulses independently of the queue.
        stop_timestamp = tick.analysis.stop_timestamp * 2
        command_times  = [timestamp for timestamp, _ in updates]
        expected       = []
        pulse          = command_times[0] + 4
        while pulse < stop_timestamp:
            expected.append(pulse // 2)
            update = bisect_right(command_times, pulse - 4) - 1
            pulse += updates[update][1]
        neurons.interrupt(channels)

        # In real time the background publisher can commit further pulses after
        # the loop ends. Compare only the window returned by loop analysis.
        window_written = [(timestamp, channel) for timestamp, channel in written if timestamp * 2 < stop_timestamp]
        for channel in channels:
            assert [timestamp for timestamp, ch in window_written if ch == channel] == expected
        assert analysed == window_written


def test_rebuild_preserves_burst_started_before_retention_window(monkeypatch):
    monkeypatch.setenv("CL_SDK_ACCELERATED_TIME", "1")
    pulses = []
    with cl.open() as neurons:
        for tick in neurons.loop(ticks_per_second=50, stop_after_seconds=7):
            pulses.extend((stim.timestamp, stim.channel) for stim in tick.analysis.stims)
            if tick.iteration == 0:
                first_pulse = neurons._stim_command_timestamp() // 2 + 2
                neurons.stim(cl.ChannelSet(1, 2), 1.0, cl.BurstDesign(100, 10))
            if tick.iteration == 300:
                # Rebuild a shared operation whose command has left the ring
                # window, while the un-interrupted channel still has pulses due.
                neurons.interrupt(2)

        expected = list(range(first_pulse, tick.analysis.stop_timestamp, 2_500))
        assert [timestamp for timestamp, channel in pulses if channel == 1] == expected
