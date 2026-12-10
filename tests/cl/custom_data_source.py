from __future__ import annotations

import threading
import time

import numpy as np

from cl.sim import (
    DataSourceBatch,
    DataSourceSpike,
    DataSourceStim,
    LiveDataSink,
    LiveSimulatorDataSource,
    SimulatorDataSource,
    SimulatorDataSourceMetadata,
)
from cl.sim._data_source import (
    DEFAULT_CHANNEL_COUNT,
    DEFAULT_FRAMES_PER_SECOND,
    DEFAULT_UV_PER_SAMPLE_UNIT,
)
from cl._sim._data_buffer import SPIKE_SAMPLES_TOTAL

class DeterministicSource(SimulatorDataSource):
    def __init__(self, spike_channel: int = 3, sample_offset: int = 0):
        self._spike_channel = spike_channel
        self._sample_offset = sample_offset
        self._metadata      = SimulatorDataSourceMetadata(
            channel_count      = 64,
            frames_per_second  = 25_000,
            uV_per_sample_unit = 0.195,
            start_timestamp    = 0,
        )

    @property
    def metadata(self) -> SimulatorDataSourceMetadata:
        return self._metadata

    def read(self, from_timestamp: int, frame_count: int) -> DataSourceBatch:
        frames = np.zeros((frame_count, self._metadata.channel_count), dtype=np.int16)
        frames[:, 0] = np.arange(from_timestamp, from_timestamp + frame_count, dtype=np.int64) % 32_000
        frames[:, 1] = self._sample_offset

        spikes = []
        spike_ts = 125
        if from_timestamp <= spike_ts < from_timestamp + frame_count:
            spikes.append(DataSourceSpike(
                timestamp = spike_ts,
                channel   = self._spike_channel,
                samples   = np.arange(SPIKE_SAMPLES_TOTAL, dtype=np.float32),
            ))

        return DataSourceBatch(frames=frames, spikes=spikes)

def make_source(spike_channel: int = 3, sample_offset: int = 0) -> DeterministicSource:
    return DeterministicSource(spike_channel=spike_channel, sample_offset=sample_offset)


class DeterministicRawSpikeSource(SimulatorDataSource):
    """Emit deterministic raw frames and one spike event."""

    def __init__(self):
        self._metadata = SimulatorDataSourceMetadata(
            channel_count      = DEFAULT_CHANNEL_COUNT,
            frames_per_second  = DEFAULT_FRAMES_PER_SECOND,
            uV_per_sample_unit = DEFAULT_UV_PER_SAMPLE_UNIT,
            start_timestamp    = 0,
        )

    @property
    def metadata(self) -> SimulatorDataSourceMetadata:
        return self._metadata

    def read(self, from_timestamp: int, frame_count: int) -> DataSourceBatch:
        to_timestamp = from_timestamp + frame_count
        frames       = np.zeros((frame_count, self._metadata.channel_count), dtype=np.int16)
        frames[:, 5] = np.arange(from_timestamp, to_timestamp, dtype=np.int64)
        spikes = []
        if from_timestamp <= 125 < to_timestamp:
            spikes.append(DataSourceSpike(timestamp=125, channel=5))
        return DataSourceBatch(frames=frames, spikes=spikes)


def make_deterministic_raw_spike_source() -> DeterministicRawSpikeSource:
    return DeterministicRawSpikeSource()


class StimAwareSource(SimulatorDataSource):
    def __init__(self):
        self._metadata = SimulatorDataSourceMetadata(
            channel_count      = 64,
            frames_per_second  = 25_000,
            uV_per_sample_unit = 0.195,
            start_timestamp    = 0,
        )
        self._stims: list[DataSourceStim] = []

    @property
    def metadata(self) -> SimulatorDataSourceMetadata:
        return self._metadata

    def on_stim(self, stim: DataSourceStim) -> None:
        self._stims.append(stim)

    def read(self, from_timestamp: int, frame_count: int) -> DataSourceBatch:
        frames = np.zeros((frame_count, self._metadata.channel_count), dtype=np.int16)
        to_timestamp = from_timestamp + frame_count
        for stim_index, stim in enumerate(self._stims, start=1):
            if stim.timestamp >= to_timestamp:
                break
            frame_index = max(0, stim.timestamp - from_timestamp)
            if frame_index >= frame_count:
                continue
            first_current = stim.phase_currents_uA[0] if stim.phase_currents_uA else 0.0
            last_current  = stim.phase_currents_uA[-1] if stim.phase_currents_uA else 0.0
            frames[frame_index:, 3] = stim_index
            frames[frame_index:, 4] = stim.channel
            frames[frame_index:, 5] = len(stim.phase_durations_us)
            frames[frame_index:, 6] = stim.duration_us
            frames[frame_index:, 7] = int(round(first_current * 1000))
            frames[frame_index:, 8] = int(round(last_current * 1000))
        return DataSourceBatch(frames=frames)

def make_stim_aware_source() -> StimAwareSource:
    return StimAwareSource()

class SlowStimAwareSource(StimAwareSource):
    """
    Stim-aware source that simulates a slow read() by a settable time.sleep()
    and additionally emits a periodic ground-truth spike.

    Channel 9 reports the exact `DataSourceStim.timestamp` this source
    received, in addition to the base stim-encoding channels (3-8) that show
    where the stim is made available to the data source's read().

    In accelerated-time, closed loop read is conducted in batches related to the
    loop speed (i.e. 250 frames at 100 Hz). In real-time, producer does small
    incremental batch reads in accordance with wall-clock to maintain visualiser
    function when user code is idle.

    Data sources that add any meaningful overhead in read() could see maximum
    one batch (of read) delay in real-time. In any case, stim timestamps remain
    accurate. This is a non-issue for accelerated time. Running the producer
    at the system rate of 25 kHz also reduces this at the cost of higher CPU
    usage.
    """

    def __init__(
        self,
        read_delay_seconds: float = 0.02,
        spike_period      : int   = 2500,
        spike_channel     : int   = 5,
    ):
        super().__init__()
        self._read_delay_seconds = float(read_delay_seconds)
        self._spike_period       = int(spike_period)
        self._spike_channel      = int(spike_channel)

    def read(self, from_timestamp: int, frame_count: int) -> DataSourceBatch:
        # Simulate a source whose pre-read work has a variable amount of overhead
        # simulated with time.sleep
        time.sleep(self._read_delay_seconds)
        batch = super().read(from_timestamp, frame_count)
        assert batch.frames is not None, "StimAwareSource.read() always returns frames"
        frames = batch.frames

        to_timestamp = from_timestamp + frame_count
        for stim in self._stims:
            if stim.timestamp >= to_timestamp:
                break
            # frame_index identifies which read() batch the stim was first
            # presented to, and where within that batch its effect should start.
            # Relative to the stim timestamp, skipped if batch is early,
            # indicative if batch is on time, clamped to zero if batch is late
            frame_index = max(0, stim.timestamp - from_timestamp)
            if frame_index >= frame_count:
                continue
            frames[frame_index:, 9] = stim.timestamp # actual stim timestamp

        # Emit one ground-truth spike at every exact multiple of spike_period within
        # this batch's range [from_timestamp, to_timestamp)
        first = ((from_timestamp + self._spike_period - 1) // self._spike_period) * self._spike_period
        spikes = [
            DataSourceSpike(
                timestamp = ts,
                channel   = self._spike_channel,
                samples   = np.zeros(SPIKE_SAMPLES_TOTAL, dtype=np.float32),
            )
            for ts in range(max(first, self._spike_period), to_timestamp, self._spike_period)
        ]
        return DataSourceBatch(frames=frames, spikes=spikes)

def make_slow_stim_aware_source(
    read_delay_seconds: float = 0.02,
    spike_period      : int   = 2500,
    spike_channel     : int   = 5,
) -> SlowStimAwareSource:
    return SlowStimAwareSource(
        read_delay_seconds = read_delay_seconds,
        spike_period       = spike_period,
        spike_channel      = spike_channel,
    )

class ToySourceError(Exception):
    """Custom exception raised by RaisingSource to exercise crash propagation."""

class RaisingSource(SimulatorDataSource):
    """Source whose read() always raises, to verify subprocess crashes surface."""

    def __init__(self):
        self._metadata = SimulatorDataSourceMetadata(
            channel_count      = 64,
            frames_per_second  = 25_000,
            uV_per_sample_unit = 0.195,
            start_timestamp    = 0,
        )

    @property
    def metadata(self) -> SimulatorDataSourceMetadata:
        return self._metadata

    def read(self, from_timestamp: int, frame_count: int) -> DataSourceBatch:
        raise ToySourceError("data source error")

def make_raising_source() -> RaisingSource:
    return RaisingSource()

class ThreadedLiveSource(LiveSimulatorDataSource):
    def __init__(self, sample_offset: int = 0, batch_frames: int = 5):
        self._sample_offset = sample_offset
        self._batch_frames  = batch_frames
        self._stop_event    = threading.Event()
        self._thread: threading.Thread | None = None
        self._sink  : LiveDataSink | None     = None
        super().__init__(
            metadata             = SimulatorDataSourceMetadata(
                channel_count      = 64,
                frames_per_second  = 25_000,
                uV_per_sample_unit = 0.195,
                start_timestamp    = 0,
            ),
            max_buffer_frames    = 128,
            read_timeout_seconds = 5.0,
        )

    def start(self, sink: LiveDataSink) -> None:
        self._sink = sink
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, args=(sink,), daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._sink is not None:
            self._sink.close()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def _run(self, sink: LiveDataSink) -> None:
        try:
            while not self._stop_event.is_set():
                start_ts = sink.next_timestamp
                stop_ts  = start_ts + self._batch_frames
                frames   = np.zeros((self._batch_frames, self.metadata.channel_count), dtype=np.int16)
                frames[:, 0] = np.arange(start_ts, stop_ts, dtype=np.int64) % 32_000
                frames[:, 2] = self._sample_offset
                sink.emit_batch(DataSourceBatch(
                    frames = frames,
                    spikes = [DataSourceSpike(timestamp=start_ts + 1, channel=6)],
                ))
        except RuntimeError:
            pass

def make_live_source(sample_offset: int = 0, batch_frames: int = 5) -> ThreadedLiveSource:
    return ThreadedLiveSource(sample_offset=sample_offset, batch_frames=batch_frames)

class ReactiveLiveSource(LiveSimulatorDataSource):
    def __init__(self, batch_frames: int = 5, max_buffer_frames: int = 64):
        self._batch_frames = batch_frames
        self._stop_event   = threading.Event()
        self._thread: threading.Thread | None = None
        self._sink  : LiveDataSink | None     = None
        super().__init__(
            metadata=SimulatorDataSourceMetadata(
                channel_count      = 64,
                frames_per_second  = 25_000,
                uV_per_sample_unit = 0.195,
                start_timestamp    = 0,
            ),
            max_buffer_frames    = max_buffer_frames,
            read_timeout_seconds = 5.0,
        )

    def start(self, sink: LiveDataSink) -> None:
        self._sink = sink
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, args=(sink,), daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._sink is not None:
            self._sink.close()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def on_stim(self, stim: DataSourceStim) -> None:
        if self._sink is None:
            return
        spike_ts = max(stim.timestamp + 1, self._sink.read_timestamp)
        self._sink.emit_spikes(
            [
                DataSourceSpike(
                    timestamp = spike_ts,
                    channel   = stim.channel,
                    samples   = np.zeros(SPIKE_SAMPLES_TOTAL, dtype=np.float32),
                )
            ]
        )

    def _run(self, sink: LiveDataSink) -> None:
        try:
            while not self._stop_event.is_set():
                frames = np.zeros(
                    (self._batch_frames, self.metadata.channel_count), dtype=np.int16
                )
                sink.emit_frames(frames)
        except RuntimeError:
            pass

def make_reactive_live_source(
    batch_frames: int = 5, max_buffer_frames: int = 64
) -> ReactiveLiveSource:
    return ReactiveLiveSource(batch_frames=batch_frames, max_buffer_frames=max_buffer_frames)
