"""Parity, compatibility and caching tests for the shared recording reader."""
from pathlib import Path

import msgpack
import numpy as np
import pytest

from cl._sim._recording_reader import RecordingReader
from cl.playback.__main__ import _load_recording_metadata, _main
from cl.sim._data_source import FileRecordingDataSource

from ._playback_test_helpers import START, DURATION, WAVEFORM, write_recording


@pytest.mark.parametrize("relative", (True, False))
def test_shared_reader_preserves_hardware_waveforms_and_timestamps(tmp_path: Path, relative: bool) -> None:
    path, frames = write_recording(tmp_path, relative=relative)
    reader = RecordingReader(path, include_events=True)
    reader.open()
    try:
        np.testing.assert_array_equal(reader.read_frames(0, DURATION), frames)
        spikes = reader.read_spikes(0, DURATION, START)
        assert [spike.timestamp for spike in spikes] == [START, START + 500, START + DURATION - 1]
        for spike in spikes:
            np.testing.assert_array_equal(spike.samples, WAVEFORM)
            assert spike.channel_mean_sample == 0
        assert [stim.timestamp for stim in reader.read_stims(0, DURATION + 1, START)] == [START, START + 700, START + DURATION]
        events = reader.read_streams(0, DURATION + 1, START)
        assert [event.timestamp for event in events] == [START, START + 600, START + DURATION - 1, START + DURATION]
        assert [msgpack.unpackb(event.data)["frame"] for event in events] == [0, 600, DURATION - 1, DURATION]
    finally:
        reader.close()


@pytest.mark.parametrize("relative", (True, False))
def test_looping_source_preserves_frames_and_spikes_across_offset_and_wrap(tmp_path: Path, relative: bool) -> None:
    path, frames = write_recording(tmp_path, relative=relative)
    source = FileRecordingDataSource(path, replay_start_offset=500)
    source.open()
    try:
        count = DURATION * 2 + 100
        batch = source.read(START, count)
        indices = (np.arange(count) + 500) % DURATION
        np.testing.assert_array_equal(batch.frames, frames[indices])
        expected = [START + index for index, file_index in enumerate(indices) if file_index in (0, 500, DURATION - 1)]
        assert [spike.timestamp for spike in batch.spikes] == expected
        for spike in batch.spikes:
            np.testing.assert_array_equal(spike.samples, WAVEFORM)
    finally:
        source.close()


@pytest.mark.parametrize("samples", (True, False))
def test_missing_snippets_and_optional_raw_samples(tmp_path: Path, samples: bool) -> None:
    path, _ = write_recording(tmp_path, snippets=False, samples=samples)
    reader = RecordingReader(path)
    reader.open()
    try:
        assert reader.read_frames(0, 100).shape == (100, 2)
        spikes = reader.read_spikes(0, DURATION, START)
        assert len(spikes) == 3
        assert all(np.array_equal(spike.samples, np.zeros(75, np.float32)) for spike in spikes)
    finally:
        reader.close()


def test_cache_and_sequential_event_cursor_avoid_repeated_file_reads(tmp_path: Path, monkeypatch) -> None:
    path, _ = write_recording(tmp_path)
    reader = RecordingReader(path)
    reader.open()
    try:
        sample_node = reader.recording.samples
        fetches = []
        class CountedSamples:
            def __getitem__(self, window):
                fetches.append(window)
                return sample_node[window]
        reader.recording.samples = CountedSamples()
        search = np.searchsorted
        searches = []
        def counted_search(*args, **kwargs):
            searches.append(args[1])
            return search(*args, **kwargs)
        monkeypatch.setattr(np, "searchsorted", counted_search)
        found = []
        for index in range(1_000):
            reader.read_frames(index, 1)
            found.extend(reader.read_spikes(index, index + 1, START))
        assert len(fetches) == 1
        assert len(searches) == 1
        assert [spike.timestamp for spike in found] == [START, START + 500]
        assert [spike.timestamp for spike in reader.read_spikes(0, 1_000, START)] == [START, START + 500]
        assert len(searches) == 2  # A backwards seek searches again.
    finally:
        reader.close()


@pytest.mark.parametrize("rate", (12_500, 30_000))
def test_unsupported_rate_is_rejected_before_cli_start(tmp_path: Path, monkeypatch, capsys, rate: int) -> None:
    path, _ = write_recording(tmp_path, rate=rate)
    with pytest.raises(ValueError, match="Only 25000 Hz"):
        FileRecordingDataSource(path)
    reader = RecordingReader(path)
    with pytest.raises(ValueError, match="Only 25000 Hz"):
        reader.open()
    assert reader.recording is None
    monkeypatch.setattr("sys.argv", ["cl.playback", str(path)])
    assert _main() == 1
    assert f"got {rate} Hz" in capsys.readouterr().err


def test_cli_metadata_preserves_app_stream_attributes(tmp_path: Path) -> None:
    path, _ = write_recording(tmp_path)
    metadata = _load_recording_metadata(path)
    assert metadata.frames_per_second == 25_000
    assert metadata.start_timestamp == START
    assert metadata.data_stream_attributes == {"state": {"name": "test app"}}
