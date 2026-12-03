"""The cohort cells of the overview: strategies of each mouse, performance by stage, who follows whom."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

import lecilab_behavior_analysis.reports.overview as overview
from lecilab_behavior_analysis.metrics.occupancy import get_followers_matrix
from lecilab_behavior_analysis.metrics.performance import get_performance_by_trials_in_stage
from lecilab_behavior_analysis.plots import bias_triangle_plot, plot_transition_network_with_curved_edges
from lecilab_behavior_analysis.style import use_style


def test_followers_matrix():
    start = pd.Timestamp("2026-12-01 10:00")
    sessions = pd.DataFrame(
        {
            "subject": ["A", "B", "B", "A", "C"],
            "start_time": [start + pd.Timedelta(hours=h) for h in (0, 1, 2, 3, 10)],
        }
    )
    sessions["end_time"] = sessions["start_time"] + pd.Timedelta(minutes=30)
    matrix = get_followers_matrix(sessions)
    # A -> B, B -> B (not counted), B -> A, A -> C
    assert matrix.loc["A", "B"] == 1 and matrix.loc["B", "A"] == 1 and matrix.loc["A", "C"] == 1
    assert np.trace(matrix.to_numpy()) == 0 and matrix.to_numpy().sum() == 3
    # C came more than 6 hours after A left
    assert get_followers_matrix(sessions, max_gap_minutes=60).loc["A", "C"] == 0


def test_performance_by_trials_in_stage():
    df = pd.DataFrame(
        {
            "subject": ["m"] * 6,
            "total_trial": range(6),
            "current_training_stage": ["Habituation", "easy", "easy", "hard", "easy", "easy"],
            "correct": [None, True, None, False, True, True],
        }
    )
    table = get_performance_by_trials_in_stage(df, bin_size=2)
    easy = table[table["current_training_stage"] == "easy"]
    # four easy trials (after going back to easy too), a timeout counts as an error
    assert easy["trials_in_stage"].tolist() == [2, 4]
    assert easy["performance"].tolist() == [0.5, 1.0]
    assert "Habituation" not in set(table["current_training_stage"])


def test_bias_triangle_a_point_per_mouse():
    points = pd.DataFrame(
        {"subject": ["A", "B"], "left_right_bias": [0.2, -0.3], "alternating_bias": [0.5, 0.3], "n_trials": [80, 90]}
    )
    for name in ("report", "full"):
        with use_style(name):
            fig, ax = plt.subplots()
            bias_triangle_plot(points, hue="subject", palette={"A": "red", "B": "blue"}, ax=ax)
            assert [t.get_text() for t in ax.get_legend().get_texts()] == ["A", "B"]
            numbers = {t.get_text() for t in ax.texts} >= {"80", "90"}
            assert numbers == (name == "full")
            plt.close(fig)


def test_network_on_given_axes():
    matrix = pd.DataFrame([[3, 2], [1, 0]], index=["A", "B"], columns=["A", "B"])
    fig, ax = plt.subplots()
    assert plot_transition_network_with_curved_edges(matrix, ax=ax, node_colors={"A": "red"}) is fig
    assert matrix.loc["A", "A"] == 3  # the input is not changed
    plt.close("all")


def test_cohort_cells(prepared_trials):
    overview.reset_failed_cells()
    for style in (None, "publication"):
        for cell in (overview.strategies_figure, overview.stage_performance_figure, overview.box_occupancy_figure):
            fig = cell(prepared_trials, style=style)
            assert isinstance(fig, Figure)
            plt.close(fig)
    assert overview.failed_cells() == []
    recent = overview.last_hours(prepared_trials, hours=48)
    assert 0 < len(recent) < len(prepared_trials)
    assert list(overview.subject_colors(["b", "a"])) == ["a", "b"]
