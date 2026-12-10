from __future__ import annotations
from typing import TYPE_CHECKING

import numpy as np
from numpy import ndarray

from .. import Spike
from .util import deprecated

if TYPE_CHECKING:
    from matplotlib.axes import Axes

def uV_formatter(value, _) -> str:
    """
    A function to be passed to matplotlib.ticker.FuncFormatter to format value as microvolts.
    @private -- hide from docs
    """
    return f"{value} µV"

def plot_spike(
    spike:      tuple[int, int, np.ndarray[tuple[int], np.dtype[np.float64]]] | Spike,
    figsize:    tuple[int, int]            = (6, 2),
    title:      str | None                 = None,
    save_path:  str | None                 = None,
    ax:         Axes | None                = None,
):
    """
    Creates a plot of a single spike.

    Args:
        spike:     Either a Spike object or a tuple of (timestamp, channel, samples).
        figsize:   Size of the plot figure.
        title:     Title for the plot, if not provided, a default will be used.
        save_path: Path to the save the plot instead of showing it.
        ax:        Axes draw the plots. (Defaults to None).

    Return:
        Axes: Axes on which the plot was drawn.

    For example:

    ```python
    from cl import RecordingView
    from cl.util import plot_spike
    recording = RecordingView(file_path)

    # Plot the largest N spikes
    N = 5
    largest_spikes = sorted(
        recording.spikes[:],
        key     = lambda spike: max(spike["samples"]) - min(spike["samples"]),
        reverse = True
        )[:N]

    for spike in largest_spikes:
        plot_spike(spike)
    ```
    """
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    import matplotlib.ticker as ticker

    if isinstance(spike, np.void) or isinstance(spike, tuple):
        timestamp, channel, samples = spike
    else:
        timestamp = spike.timestamp
        channel   = spike.channel
        samples   = spike.samples

    if ax is None:
        # Create figure and axes if not provided
        fig = plt.figure(figsize=figsize)
        gs  = GridSpec(nrows=1, ncols=1)
        ax  = fig.add_subplot(gs[0, 0])
    else:
        fig = None

    ax.plot(samples)
    ax.axvline(x=25, color="gray", linestyle=":", linewidth=1)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(uV_formatter))

    if title is None:
        title = f"Spike on Channel {channel} at Timestamp {timestamp}"
    ax.set_xlabel(title)

    if save_path is None and fig is not None:
        plt.show(block=True)
    else:
        plt.savefig(str(save_path))

    return ax
