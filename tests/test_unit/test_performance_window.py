"""The running window of the performance in the summary of a session."""

import numpy as np
import pandas as pd
import pytest

from lecilab_behavior_analysis.metrics.performance import adaptive_window, get_running_performance


@pytest.mark.parametrize("n, window", [(5, 10), (30, 10), (60, 15), (80, 20), (500, 20), (1000, 40)])
def test_window_adapts_to_the_trials(n, window):
    assert adaptive_window(n) == window


def _trials(n, **columns) -> pd.DataFrame:
    df = pd.DataFrame({"subject": "m", "session": 1, "trial": range(n), "correct": [True, False] * (n // 2)})
    return df.assign(**columns)


def test_a_point_per_trial_after_the_first_window():
    running = get_running_performance(_trials(200))
    assert len(running) == 200 - 20 + 1
    assert set(running["trials"]) == {20} and running["performance"].eq(50).all()
    assert get_running_performance(_trials(8)).empty


def test_each_difficulty_has_its_window():
    df = _trials(1000, difficulty=np.where(np.arange(1000) % 20 == 0, "hard", "easy"))
    running = get_running_performance(df, ["difficulty"])
    assert running.groupby("difficulty")["trials"].first().to_dict() == {"easy": 38, "hard": 12}


def test_timeouts_are_errors_and_lines_stop_in_pauses():
    df = _trials(300, stage=["a"] * 100 + ["b"] * 100 + ["a"] * 100, correct=None)
    running = get_running_performance(df, ["stage"])
    assert running["performance"].eq(0).all()
    assert running[running["stage"] == "a"]["segment"].nunique() == 2
