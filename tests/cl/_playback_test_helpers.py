"""Small recordings with hardware-compatible waveform and event layouts."""
from pathlib import Path

import msgpack
import numpy as np
import tables

START        = 10_000
DURATION     = 2_501
WAVEFORM     = np.linspace(-20, 10, 75, dtype=np.float32)
WAVEFORM[25] = -100


def write_recording(directory: Path, *, relative: bool = True, snippets: bool = True, samples: bool = True,
                    rate: int = 25_000) -> tuple[Path, np.ndarray]:
    path   = directory / "playback.h5"
    frames = np.arange(DURATION * 2, dtype=np.int16).reshape(-1, 2)
    with tables.open_file(str(path), "w") as file:
        for name, value in {
            "channel_count"     : 2, "frames_per_second": rate, "sampling_frequency": rate,
            "duration_frames"   : DURATION, "duration_seconds": DURATION / rate, "start_timestamp": START,
            "uV_per_sample_unit": 0.195, "application": {},
            "file_format"       : {"version": 2 if relative else 1, "stim_and_spike_timestamps_relative_to_start": relative},
        }.items():
            file.root._v_attrs[name] = value
        if samples:
            data = file.create_earray("/", "samples", tables.Int16Atom(), (0, 2))
            data.append(frames)
        spike_columns = {"timestamp": tables.Int64Col(pos=0), "channel": tables.UInt8Col(pos=1)}
        if snippets:
            spike_columns["samples"] = tables.Float32Col(shape=(75,), pos=2)
        spikes = file.create_table("/", "spikes", spike_columns)
        for timestamp in (0, 500, DURATION - 1):
            row = spikes.row
            row["timestamp"] = timestamp + (0 if relative else START)
            row["channel"] = 1
            if snippets:
                row["samples"] = WAVEFORM
            row.append()
        spikes.flush()
        stims = file.create_table("/", "stims", {
            "timestamp": tables.Int64Col(pos=0),
            "channel"  : tables.UInt8Col(pos=1),
        })
        for timestamp in (0, 700, DURATION):
            row = stims.row
            row["timestamp"], row["channel"] = timestamp + (0 if relative else START), 1
            row.append()
        stims.flush()
        file.create_group("/", "data_stream")
        stream = file.create_group("/data_stream", "state")
        stream._v_attrs.application = {"name": "test app"}
        index = file.create_table(stream, "index", {
            "timestamp"  : tables.Int64Col(pos=0),
            "start_index": tables.UInt64Col(pos=1),
            "end_index"  : tables.UInt64Col(pos=2),
        })
        heap = file.create_earray(stream, "data", tables.UInt8Atom(), (0,))
        for timestamp in (0, 600, DURATION - 1, DURATION):
            payload = msgpack.packb({"frame": timestamp})
            row = index.row
            row["timestamp"], row["start_index"] = timestamp, len(heap)
            heap.append(np.frombuffer(payload, dtype=np.uint8))
            row["end_index"] = len(heap)
            row.append()
        index.flush()
    return path, frames
