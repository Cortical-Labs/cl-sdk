"""Cached HDF5 reads shared by interactive playback and looping simulation."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ._data_buffer import DEFAULT_FRAMES_PER_SECOND, SPIKE_SAMPLES_TOTAL, DataStreamEventRecord, SpikeRecord, StimRecord

if TYPE_CHECKING:
    from cl.recording_view import RecordingView

_logger = logging.getLogger("cl.recording_reader")

def validate_recording_rate(frames_per_second: int) -> None:
    """Reject recording rates that the SDK cannot currently play."""
    if frames_per_second != DEFAULT_FRAMES_PER_SECOND:
        raise ValueError(f"Only {DEFAULT_FRAMES_PER_SECOND} Hz recordings are supported; got {frames_per_second} Hz")

@dataclass(frozen=True)
class RecordingFileMetadata:
    channel_count     : int
    frames_per_second : int
    uV_per_sample_unit: float
    start_timestamp   : int
    duration_frames   : int

    @classmethod
    def from_recording(cls, recording: RecordingView) -> RecordingFileMetadata:
        attrs = recording.attributes
        rate  = attrs["frames_per_second"]
        validate_recording_rate(rate)
        result = cls(
            channel_count      = int(attrs["channel_count"]),
            frames_per_second  = int(rate),
            uV_per_sample_unit = float(attrs.get("uV_per_sample_unit", 0.195)),
            start_timestamp    = int(attrs["start_timestamp"]),
            duration_frames    = int(attrs["duration_frames"]),
        )
        if result.channel_count <= 0 or result.start_timestamp < 0 or result.duration_frames <= 0:
            raise ValueError("Recording must have positive channel_count/duration_frames and a non-negative start_timestamp")
        return result

class _EventIndex:
    """Search after a seek, then advance a cursor through sequential reads."""

    def __init__(self, table, timestamp_offset: int = 0):
        self.table      = table
        self.timestamps = table.col("timestamp").astype(np.int64) - timestamp_offset
        self._cursor    = 0
        self._previous_end: int | None = None

    def bounds(self, start: int, end: int) -> tuple[int, int]:
        if start != self._previous_end:
            self._cursor = int(np.searchsorted(self.timestamps, start, side="left"))
        left = self._cursor
        while self._cursor < len(self.timestamps) and self.timestamps[self._cursor] < end:
            self._cursor += 1
        self._previous_end = end
        return left, self._cursor

    def rows(self, start: int, end: int):
        left, right = self.bounds(start, end)
        return left, self.table.read(left, right) if left < right else ()

class RecordingReader:
    """Read file-relative windows; waveform snippets are already centred µV."""

    def __init__(self, path: str | Path, *, include_events: bool = False):
        self.path               = str(path)
        self.include_events     = include_events
        self._cache_start       = 0
        self._warned_no_samples = False
        self.recording   : RecordingView         | None = None
        self.metadata    : RecordingFileMetadata | None = None
        self._frame_cache: np.ndarray            | None = None
        self._spikes     : _EventIndex           | None = None
        self._stims      : _EventIndex           | None = None
        self._streams    : dict[str, _EventIndex]       = {}

    def open(self) -> None:
        from cl.util import RecordingView
        self.recording = RecordingView(self.path)
        try:
            self.metadata   = RecordingFileMetadata.from_recording(self.recording)
            attrs           = self.recording.attributes
            relative_events = attrs.get("file_format", {}).get("stim_and_spike_timestamps_relative_to_start", True)
            offset          = 0 if relative_events else self.metadata.start_timestamp
            if self.recording.spikes is not None:
                self._spikes = _EventIndex(self.recording.spikes, offset)
            if self.include_events:
                if self.recording.stims is not None:
                    self._stims = _EventIndex(self.recording.stims, offset)
                if self.recording.data_streams is not None:
                    for name, group in self.recording.file.root.data_stream._v_children.items():
                        if hasattr(group, "index"):
                            # Data-stream timestamps were always relative, including legacy recordings.
                            self._streams[name] = _EventIndex(group.index)
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        if self.recording is not None:
            self.recording.close()
            self.recording = None
        self._frame_cache = None
        self._spikes = self._stims = None
        self._streams.clear()

    def read_frames(self, start: int, count: int) -> np.ndarray:
        assert self.recording is not None and self.metadata is not None
        if start < 0 or count < 0 or start + count > self.metadata.duration_frames:
            raise ValueError("Sample window is outside the recording")
        if self.recording.samples is None:
            if not self._warned_no_samples:
                _logger.warning("Recording %s has no sample data; producing zero-valued frames", self.path)
                self._warned_no_samples = True
            return np.zeros((count, self.metadata.channel_count), dtype=np.int16)

        end = start + count
        if self._frame_cache is None or start < self._cache_start or end > self._cache_start + len(self._frame_cache):
            cache_size        = max(count, self.metadata.frames_per_second // 4)
            cache_end         = min(self.metadata.duration_frames, start + cache_size)
            self._frame_cache = np.asarray(self.recording.samples[start:cache_end], dtype=np.int16)
            self._cache_start = start
        frames = self._frame_cache[start - self._cache_start:end - self._cache_start]
        if frames.shape != (count, self.metadata.channel_count):
            raise ValueError("Recording sample data does not match its declared shape/duration")
        return frames

    def read_spikes(self, start: int, end: int, timestamp_offset: int) -> list[SpikeRecord]:
        if self._spikes is None:
            return []
        left, rows = self._spikes.rows(start, end)
        result = []
        for index, row in enumerate(rows, left):
            # Hardware recordings store Spike.samples after baseline subtraction and conversion to µV.
            samples = (np.ascontiguousarray(row["samples"], dtype=np.float32) if "samples" in row.dtype.names
                       else np.zeros(SPIKE_SAMPLES_TOTAL, dtype=np.float32))
            result.append(SpikeRecord(
                timestamp           = int(self._spikes.timestamps[index]) + timestamp_offset,
                channel             = int(row["channel"]),
                channel_mean_sample = float(row["channel_mean_sample"]) if "channel_mean_sample" in row.dtype.names else 0.0,
                samples             = samples,
            ))
        return result

    def read_stims(self, start: int, end: int, timestamp_offset: int) -> list[StimRecord]:
        if self._stims is None:
            return []
        left, rows = self._stims.rows(start, end)
        return [StimRecord(
            timestamp          = int(self._stims.timestamps[index]) + timestamp_offset,
            intended_timestamp = int(self._stims.timestamps[index]) + timestamp_offset,
            channel            = int(row["channel"]),
        ) for index, row in enumerate(rows, left)]

    def read_streams(self, start: int, end: int, timestamp_offset: int) -> list[DataStreamEventRecord]:
        assert self.recording is not None
        events = []
        for name, index in self._streams.items():
            left, rows = index.rows(start, end)
            if len(rows) == 0:
                continue
            # Read contiguous event payloads together instead of issuing a heap read per event.
            heap_start, heap_end = int(rows[0]["start_index"]), int(rows[-1]["end_index"])
            data = self.recording.file.root.data_stream[name].data[heap_start:heap_end].tobytes()
            for row_index, row in enumerate(rows, left):
                lo, hi = int(row["start_index"]) - heap_start, int(row["end_index"]) - heap_start
                events.append(DataStreamEventRecord(
                    timestamp   = int(index.timestamps[row_index]) + timestamp_offset,
                    stream_name = name,
                    data        = data[lo:hi],
                ))
        events.sort(key=lambda event: event.timestamp)
        return events
