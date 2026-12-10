"""
Playback producer subprocess for recording replay.

This module provides a subprocess that reads from a recording file and produces
waveform, spike, stim, and datastream data at real-time rate.
The data is written to shared memory for consumption by the WebSocket server.

Unlike DataProducer, this reads ALL events (spikes, stims, datastreams) directly
from the recording file rather than from command queues.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from .._base_producer import BaseProducer, BaseProducerWorker
from .._recording_reader import RecordingReader, validate_recording_rate
from .._subprocess import PopenProcess

# Playback ticks can be much slower than the actual frame rate of the recording,
# allowing the producer to batch frames and reduce CPU/disk usage.
DEFAULT_PLAYBACK_TICK_RATE_HZ = 100

_logger = logging.getLogger("cl.playback.producer")

def _producer_main(
    replay_file_path : str,
    channel_count    : int,
    frames_per_second: int,
    duration_frames  : int,
    start_timestamp  : int,
    tick_rate_hz     : int,
    name_prefix      : str,
) -> None:
    producer = PlaybackProducerWorker(
        replay_file_path  = replay_file_path,
        channel_count     = channel_count,
        frames_per_second = frames_per_second,
        duration_frames   = duration_frames,
        start_timestamp   = start_timestamp,
        tick_rate_hz      = tick_rate_hz,
        name_prefix       = name_prefix,
    )
    BaseProducerWorker.run_in_subprocess(producer, "Playback producer")

class PlaybackProducerWorker(BaseProducerWorker):
    """
    Worker class that runs in the playback producer subprocess.

    Extends BaseProducerWorker with playback-specific functionality:
    - Duration/start_timestamp tracking
    - Pause state with start-paused behavior
    - Seek functionality
    - Stim and datastream reading from recording file
    """

    def __init__(
        self,
        replay_file_path : str,
        channel_count    : int,
        frames_per_second: int,
        duration_frames  : int,
        start_timestamp  : int,
        tick_rate_hz     : int,
        name_prefix      : str,
    ):
        validate_recording_rate(frames_per_second)
        super().__init__(
            channel_count     = channel_count,
            frames_per_second = frames_per_second,
            tick_rate_hz      = tick_rate_hz,
            name_prefix       = name_prefix,
            start_timestamp   = start_timestamp,
            duration_frames   = duration_frames,
        )
        self._replay_file_path = replay_file_path

        # Playback state
        self._paused             = True  # Start paused
        self._speed              = 1.0   # Playback speed multiplier
        self._fractional_frames  = 0.0
        self._last_seek_sequence = 0

        self._frames_per_tick = frames_per_second / tick_rate_hz
        self._reader          = RecordingReader(replay_file_path, include_events=True)

    def run(self) -> None:
        """Produce cached 10 ms batches at frame-rate-derived playback speed."""
        BaseProducerWorker.set_process_priority()
        try:
            self.attach_buffer()
            self._reader.open()
            metadata = self._reader.metadata
            assert metadata is not None and self._buffer is not None
            if (metadata.channel_count, metadata.start_timestamp, metadata.duration_frames) != (
                self._channel_count, self._start_timestamp, self._duration_frames
            ):
                raise ValueError("Recording metadata changed before playback started")
            BaseProducerWorker.disable_gc()
            self._running = True
            self._buffer.playback_end_timestamp = self._start_timestamp + self._duration_frames
            self._buffer.pause_flag = True
            self._buffer.playback_speed = self._speed
            self._buffer.producer_ready = True
            start_wall_ns = time.perf_counter_ns()
            tick_count = 0

            while self._running:
                self._process_commands()
                if not self._running:
                    break
                if self._paused:
                    time.sleep(0.01)
                    start_wall_ns = time.perf_counter_ns()
                    tick_count = 0
                    continue

                from_ts = self._current_timestamp
                end_timestamp = self._start_timestamp + self._duration_frames
                if from_ts >= end_timestamp:
                    self._paused = True
                    self._buffer.pause_flag = True
                    continue

                count = min(self._frames_for_tick(), end_timestamp - from_ts)
                tick_count += 1
                # Commit only frames whose playback time has elapsed; batching does not speed up the clock.
                self.sleep_until_next_tick(start_wall_ns, tick_count)
                if count == 0:
                    continue
                to_ts = from_ts + count
                relative_from = from_ts - self._start_timestamp
                relative_to = to_ts - self._start_timestamp
                event_end = relative_to + (1 if to_ts == end_timestamp else 0)
                frames = self._reader.read_frames(relative_from, count)
                self.write_spikes_to_buffer(self._reader.read_spikes(relative_from, relative_to, self._start_timestamp))
                self.write_stims_to_buffer(self._reader.read_stims(relative_from, event_end, self._start_timestamp))
                for event in self._reader.read_streams(relative_from, event_end, self._start_timestamp):
                    self._buffer.write_datastream_event(event)
                self._buffer.stim_write_timestamp = self._start_timestamp + event_end
                self._buffer.write_frames_validated(frames, from_ts)
                self._current_timestamp = to_ts
        finally:
            self.cleanup()

    def _frames_for_tick(self) -> int:
        """Return the number of recording frames due while preserving fractional progress."""
        frames_due = self._frames_per_tick * self._speed + self._fractional_frames
        frame_count = int(frames_due)
        self._fractional_frames = frames_due - frame_count
        return frame_count

    def _process_commands(self) -> None:
        """Handle playback controls published through shared memory."""
        super()._process_commands()
        if self._buffer is None:
            return

        seek_sequence = self._buffer.playback_seek_sequence
        if seek_sequence != self._last_seek_sequence:
            self._last_seek_sequence = seek_sequence
            if seek_sequence != 0:
                self._seek_to(self._buffer.playback_seek_timestamp)

        paused = self._buffer.pause_flag
        if paused != self._paused:
            self._paused = paused
            _logger.info("Playback %s", "paused" if paused else "resumed")

        speed = self._buffer.playback_speed
        if speed != self._speed:
            self._speed = max(0.25, min(4.0, speed))
            _logger.info("Playback speed set to %.2fx", self._speed)

    def _seek_to(self, target_timestamp: int) -> None:
        """Seek to the specified timestamp."""
        # Clamp to recording bounds
        end_timestamp = self._start_timestamp + self._duration_frames
        target_timestamp = max(self._start_timestamp, min(target_timestamp, end_timestamp))

        _logger.info("Seeking to timestamp %d (from %d)", target_timestamp, self._current_timestamp)
        self._current_timestamp = target_timestamp
        self._fractional_frames = 0.0

        # Reset the buffer state for the new position
        # This clears all ring buffer indices so new data can be written from the seek position
        if self._buffer:
            self._buffer.reset_to_timestamp(target_timestamp)
            self._buffer.playback_applied_seek_sequence = self._last_seek_sequence

    def cleanup(self) -> None:
        self._reader.close()
        super().cleanup()

class PlaybackProducer(BaseProducer):
    """
    Interface to the playback producer subprocess.

    Extends BaseProducer with playback-specific functionality:
    - Seek/pause commands
    - Playback state properties

    Usage:
        producer = PlaybackProducer(recording_file, ...)
        producer.start()
        # ... control via commands ...
        producer.stop()
    """

    def __init__(
        self,
        replay_file_path : str | Path,
        channel_count    : int,
        frames_per_second: int,
        duration_frames  : int,
        start_timestamp  : int,
        tick_rate_hz     : int = DEFAULT_PLAYBACK_TICK_RATE_HZ,
    ):
        validate_recording_rate(frames_per_second)
        super().__init__(
            channel_count     = channel_count,
            frames_per_second = frames_per_second,
            start_timestamp   = start_timestamp,
            duration_frames   = duration_frames,
            tick_rate_hz      = tick_rate_hz,
        )
        self._replay_file_path = str(replay_file_path) if isinstance(replay_file_path, Path) else replay_file_path

    def _create_process(self) -> PopenProcess:
        """Create the playback producer subprocess."""
        assert self._name_prefix is not None
        return PopenProcess(
            target       = "cl._sim.playback._playback_producer:run_from_config",
            process_name = "cl-playback-producer",
            config       = {
                "replay_file_path" : self._replay_file_path,
                "channel_count"    : self._channel_count,
                "frames_per_second": self._frames_per_second,
                "duration_frames"  : self._duration_frames,
                "start_timestamp"  : self._start_timestamp,
                "tick_rate_hz"     : self._tick_rate_hz,
                "name_prefix"      : self._name_prefix,
            },
        )

    def seek_to(self, timestamp: int) -> None:
        """Seek to the specified timestamp."""
        if self._buffer:
            self._buffer.request_playback_seek(timestamp)

    def seek_relative(self, delta_frames: int) -> None:
        """Seek relative to current position by delta_frames."""
        current_ts = self.current_timestamp
        self.seek_to(current_ts + delta_frames)

    def set_speed(self, speed: float) -> None:
        """Set the playback speed (0.25 to 4.0)."""
        if self._buffer:
            self._buffer.playback_speed = speed

    @property
    def playback_speed(self) -> float:
        """Get the current playback speed from the buffer."""
        if self._buffer:
            return self._buffer.playback_speed
        return 1.0

def main() -> None:
    parser = argparse.ArgumentParser(description="Run the CL SDK playback producer subprocess")
    parser.add_argument("--process-name", default="cl-playback-producer")
    parser.add_argument("--config-json", required=True)
    args = parser.parse_args()
    config = json.loads(args.config_json)
    run_from_config(config)

def run_from_config(config: dict) -> None:
    _producer_main(**config)

if __name__ == "__main__":
    main()
