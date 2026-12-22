"""Report helpers return a figure and never raise."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from matplotlib.figure import Figure

import lecilab_behavior_analysis.reports.overview as overview
from lecilab_behavior_analysis.figures.render import PanelProblem
from lecilab_behavior_analysis.metrics.performance import get_performance_in_blocks


def test_tables(prepared_trials):
    assert isinstance(overview.trials_by_stage_table(prepared_trials), go.Figure)
    assert isinstance(overview.last_days_table(prepared_trials, n_days=3), go.Figure)
    table = overview.trials_by_stage(prepared_trials)
    assert table.drop(columns="subject").to_numpy().sum() == len(prepared_trials)


def test_last_days_counts_timeouts_as_errors():
    df = pd.DataFrame(
        {
            "subject": ["m"] * 4,
            "year_month_day": ["2026-11-10"] * 4,
            "trial": [1, 2, 3, 4],
            "correct": [True, None, True, False],
        }
    )
    table = overview.last_days(df, n_days=1)
    assert table.loc[0, "performance_2026-11-10"] == "0.500"
    assert table.loc[0, "trials_2026-11-10"] == 4


def test_figures(prepared_trials):
    assert isinstance(overview.performance_over_trials_figure(prepared_trials), go.Figure)
    assert isinstance(overview.box_occupancy_figure(prepared_trials), Figure)
    assert isinstance(overview.cohort_trials_and_performance_figure(prepared_trials), Figure)


def test_problems_table():
    assert isinstance(overview.problems_table({}), go.Figure)
    problems = {"NUO003": [PanelProblem("reaction time plot", "ValueError", "boom")]}
    assert isinstance(overview.problems_table(problems), go.Figure)


def test_cells_never_raise():
    broken = pd.DataFrame({"nothing": [1]})
    fig = overview.cohort_trials_and_performance_figure(broken)
    assert "Could not generate" in fig.axes[0].texts[0].get_text()
    fig = overview.trials_by_stage_table(broken)
    assert "Could not generate" in fig.layout.annotations[0].text


def test_failed_cells_are_recorded():
    overview.reset_failed_cells()
    overview.cohort_trials_and_performance_figure(pd.DataFrame({"nothing": [1]}))
    failed = overview.failed_cells()
    assert [p.panel for p in failed] == ["Trials and performance of the cohort"]
    overview.reset_failed_cells()
    assert overview.failed_cells() == []


def test_tv_report_without_logs():
    overview.reset_failed_cells()
    fig = overview.tv_report_table(None, None)
    assert "No events" in fig.layout.annotations[0].text
    assert overview.failed_cells() == []


def test_performance_over_trials_is_one_line_per_mouse_or_difficulty(prepared_trials):
    many = pd.concat([prepared_trials.assign(subject="A"), prepared_trials.head(300).assign(subject="B")])
    fig = overview.performance_over_trials_figure(many)
    shown = [trace for trace in fig.data if trace.visible is True]
    assert [trace.name for trace in shown] == ["A", "B"]
    assert all(1 < len(trace.x) <= 61 for trace in shown)
    assert sum(shown[0].customdata) == len(prepared_trials)  # every trial is in one point
    split = [trace for trace in fig.data if trace.visible is False]
    assert {trace.name for trace in split} >= {"A easy", "A hard"}
    together, by_difficulty = (button.args[0]["visible"] for button in fig.layout.updatemenus[0].buttons)
    assert all(a != b for a, b in zip(together, by_difficulty))


def test_performance_over_trials_does_not_join_periods_far_apart():
    df = pd.concat([_trials(400), _trials(4000, "other", 401).assign(difficulty="easy"), _trials(400, first=4401)])
    fig = overview.performance_over_trials_figure(df)
    hard = next(trace for trace in fig.data if trace.name == "A hard")
    easy = next(trace for trace in fig.data if trace.name == "A easy")
    assert np.isnan(hard.y.astype(float)).sum() == 1 and not np.isnan(easy.y.astype(float)).any()
    assert all(len(trace.x) <= 102 for trace in fig.data)


def _trials(n, stage="TwoAFC_auditory-cot_hard", first=1):
    return pd.DataFrame(
        {
            "subject": "A",
            "session": 1,
            "trial": range(first, first + n),
            "total_trial": range(first, first + n),
            "current_training_stage": stage,
            "difficulty": ["easy", "hard"] * (n // 2),
            "correct": [True, False] * (n // 2),
        }
    )


def test_performance_blocks_use_only_their_own_trials():
    blocks = get_performance_in_blocks(_trials(400))
    assert blocks.groupby("difficulty")["performance"].unique().str[0].to_dict() == {"easy": 100, "hard": 0}
    assert blocks["trials"].sum() == 400


@pytest.mark.parametrize("n, window", [(40, 20), (800, 20), (8000, 100), (80000, 1000)])
def test_performance_window_adapts_to_the_number_of_trials(n, window):
    blocks = get_performance_in_blocks(_trials(n), max_points=40)
    assert set(blocks["trials"]) == {window}
    assert blocks.groupby("difficulty").size().max() <= 40
    assert blocks["trials"].min() >= 20


def test_performance_lines_stop_where_the_stage_stops():
    df = pd.concat([_trials(400), _trials(4000, "other", 401), _trials(400, first=4401)])
    blocks = get_performance_in_blocks(df)
    stage = blocks[blocks["current_training_stage"] == "TwoAFC_auditory-cot_hard"]
    assert stage["segment"].nunique() == 2
    assert blocks[blocks["current_training_stage"] == "other"]["segment"].nunique() == 1


def test_daily_performance_by_difficulty_keeps_every_trial(prepared_trials):
    together = overview.daily_trials_and_performance(prepared_trials)
    split = overview.daily_trials_and_performance(prepared_trials, by_difficulty=True)
    assert split["trials"].sum() == together["trials"].sum()
