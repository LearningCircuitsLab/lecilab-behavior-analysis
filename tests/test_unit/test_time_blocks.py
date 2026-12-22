"""Plots against the date, in blocks of trials that adapt to the data, and the required holding time."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt

from lecilab_behavior_analysis.figures import subject_progress
from lecilab_behavior_analysis.metrics.performance import get_performance_by_decision_df
from lecilab_behavior_analysis.metrics.timing import add_block_times, add_time_blocks, get_center_hold_df
from lecilab_behavior_analysis.plots import mean_and_ci_by_day_plot, plot_port_holding_time_histogram


def _trials(days, per_day=60) -> pd.DataFrame:
    """One session per day, a trial per minute."""
    sessions = []
    for day in days:
        start = pd.Timestamp("2026-01-01 10:00") + pd.Timedelta(days=day)
        minutes = np.arange(per_day)
        sessions.append(pd.DataFrame({"date": start, "TRIAL_START": start.timestamp() + 60.0 * minutes}))
    df = pd.concat(sessions, ignore_index=True)
    return df.assign(port2_holds=[[0.1, 0.3]] * len(df), holding_time=np.linspace(0.1, 0.5, len(df)))


@pytest.mark.parametrize("days", [1, 3, 80, 400])
def test_blocks_adapt_to_the_length_of_the_training(days):
    sizes = add_time_blocks(_trials(range(days))).groupby("block").size()
    assert sizes.sum() == 60 * days  # every trial is in a block
    assert sizes.min() >= 10
    assert len(sizes) <= 101
    assert len(sizes) >= min(days, 50)  # and it does not lose detail


def test_blocks_stop_on_days_without_data():
    blocks = add_time_blocks(_trials([0, 1, 2, 10, 11]))
    assert blocks["segment"].nunique() == 2
    assert blocks.groupby("block")["segment"].nunique().max() == 1
    # a short session on its own keeps its point
    assert add_time_blocks(_trials([0, 5, 10], per_day=4))["block"].nunique() == 3


def test_blocks_of_little_data():
    assert add_time_blocks(_trials([0], per_day=1))["block"].tolist() == [0]
    empty = add_time_blocks(_trials([0]).iloc[:0])
    assert empty.empty and {"time", "segment", "block"} <= set(empty.columns)


def test_required_hold_follows_the_task():
    blocks = add_time_blocks(_trials(range(5)))
    holds = add_block_times(get_center_hold_df(blocks, by="block"), blocks)
    assert holds["required_hold"].is_monotonic_increasing
    assert holds["time"].is_monotonic_increasing
    without = blocks.drop(columns="holding_time")
    assert get_center_hold_df(without, by="block")["required_hold"].isna().all()
    fig, ax = plt.subplots()
    mean_and_ci_by_day_plot(holds, "hold_time", ax=ax)
    assert len(ax.collections) == 1  # the shade
    plt.close(fig)


@pytest.mark.parametrize("holding_time, bands", [(0.5, 0), (np.linspace(0.2, 0.4, 60), 1), (np.nan, None)])
def test_required_hold_on_the_histogram(holding_time, bands):
    df = _trials([0]).assign(holding_time=holding_time)
    fig, ax = plt.subplots()
    plot_port_holding_time_histogram(df, port_number=2, ax=ax)
    required = [line for line in ax.lines if line.get_label().startswith("required")]
    if bands is None:
        assert required == [] and ax.get_legend() is None
    else:
        assert required[0].get_xdata()[0] == pytest.approx(np.median(holding_time))
        assert ("to" in required[0].get_label()) == bool(bands)
    plt.close(fig)


def test_performance_by_trial_type_adapts():
    def table(n):
        kinds = {"correct_side": ["left", "left", "right", "right"], "repeat_or_alternate": ["repeat", "alternate"] * 2}
        df = pd.DataFrame({column: values * (n // 4) for column, values in kinds.items()})
        return df.assign(subject="A", session=1, trial=range(n), total_trial=range(n), correct=1.0)

    few, many = (get_performance_by_decision_df(table(n)) for n in (400, 40000))
    assert few.groupby("correct_side_repeat_or_alternate").size().tolist() == [5] * 4  # 20 trials per point
    assert many.groupby("correct_side_repeat_or_alternate").size().tolist() == [100] * 4
    assert get_performance_by_decision_df(table(4000), trial_group_size=500)["trial_group"].nunique() == 8


def test_center_port_panel_shows_the_required_hold(prepared_trials):
    fig, problems = subject_progress(prepared_trials)
    assert problems == []
    legends = [t.get_text() for ax in fig.axes if ax.get_legend() for t in ax.get_legend().get_texts()]
    assert ("required" in legends) == prepared_trials["holding_time"].notna().any()
    plt.close(fig)
