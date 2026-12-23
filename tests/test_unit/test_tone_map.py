"""The map of one number per frequency and time bin (plots.choices.tone_map_plot)."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from matplotlib import pyplot as plt

from lecilab_behavior_analysis.plots import tone_map_plot


@pytest.fixture
def values():
    """Six low and six high frequencies, 25 time bins: the low ones push to one side early."""
    weights = np.zeros((12, 25))
    weights[:6, 5:10] = -0.2
    weights[6:, 5:10] = 0.1
    return weights


@pytest.fixture
def edges():
    return np.arange(26) * 20.0  # 20 ms bins, from the start of the sound


def test_draws_the_map(values, edges):
    _fig, ax = plt.subplots()
    tone_map_plot(values, edges, ax=ax)
    assert len(ax.images) == 1
    image = ax.images[0]
    assert tuple(image.get_extent()) == (0.0, 500.0, -0.5, 11.5)
    assert image.get_clim() == (-0.2, 0.2)  # symmetric around 0, from the largest weight
    plt.close(_fig)


def test_counts_go_above_the_map(values, edges):
    """The bars are drawn on their own axes, one bar per time bin, sharing the x axis."""
    _fig, ax = plt.subplots()
    counts = np.linspace(100, 2000, 25)
    tone_map_plot(values, edges, counts=counts, ax=ax)
    bars = ax.child_axes  # drawn on a small axes of its own, right above the map
    assert len(bars) == 1 and len(bars[0].patches) == 25
    assert bars[0].get_xlim() == ax.get_xlim()
    plt.close(_fig)


def test_lines_and_labels(values, edges):
    _fig, ax = plt.subplots()
    tone_map_plot(values, edges, frequencies=np.linspace(5, 40, 12), split=5.5, mark=250, ax=ax)
    assert [line.get_ydata()[0] for line in ax.lines if line.get_ydata()[0] == 5.5]
    assert [line.get_xdata()[0] for line in ax.lines if line.get_xdata()[0] == 250]
    assert ax.get_yticklabels()[0].get_text() == "5.0"
    plt.close(_fig)


@pytest.mark.parametrize(
    "bad",
    [
        {"bin_edges": np.arange(25) * 20.0},  # one edge short
        {"counts": np.ones(24)},  # one count short
    ],
)
def test_refuses_sizes_that_do_not_fit(values, edges, bad):
    _fig, ax = plt.subplots()
    with pytest.raises(ValueError):
        tone_map_plot(values, bad.pop("bin_edges", edges), ax=ax, **bad)
    plt.close(_fig)
