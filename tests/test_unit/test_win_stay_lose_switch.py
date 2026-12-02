"""Win-stay / lose-switch: metrics.choices and plots.win_stay_lose_switch_plot."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt

from lecilab_behavior_analysis.figures import FigureData
from lecilab_behavior_analysis.figures import panels as p
from lecilab_behavior_analysis.metrics.choices import (
    add_trial_group_column,
    add_win_stay_lose_switch_columns,
    get_win_stay_lose_switch_df,
)
from lecilab_behavior_analysis.plots import win_stay_lose_switch_plot


def trials(choices, correct, subject="M1", session=1, task="TwoAFC"):
    return pd.DataFrame(
        {
            "subject": subject,
            "session": session,
            "task": task,
            "first_choice": choices,
            "correct": correct,
            "total_trial": np.arange(1, len(choices) + 1),
        }
    )


def test_columns_of_each_trial():
    df = trials(["left", "left", "right", None, "right", "right"], [True, False, True, None, False, True])
    out = add_win_stay_lose_switch_columns(df)
    assert out["previous_outcome"].fillna("none").tolist() == ["none", "win", "loss", "win", "none", "loss"]
    assert out["stay"].tolist()[1:3] == [1.0, 0.0]
    assert np.isnan(out["stay"].iloc[3]) and np.isnan(out["stay"].iloc[4])  # no choice in trial 4
    assert out["stay"].iloc[5] == 1.0


def test_probabilities():
    # after wins (trials 2, 3, 4, 8): stay, stay, switch, switch; after losses (5, 6, 7): switch, switch, stay
    choices = ["L", "L", "L", "R", "L", "R", "R", "L"]
    correct = [True, True, True, False, False, False, True, False]
    df = get_win_stay_lose_switch_df(trials(choices, correct), by="session", min_trials=1)
    row = df.iloc[0]
    assert (row["n_wins"], row["n_losses"], row["n_trials"]) == (4, 3, 7)
    assert row["win_stay"] == pytest.approx(2 / 4)
    assert row["lose_switch"] == pytest.approx(2 / 3)


def test_does_not_chain_sessions_and_leaves_out_habituation():
    a = trials(["L", "L"], [True, True], session=1)
    b = trials(["R", "R"], [True, True], session=2)
    hab = trials(["L", "R", "L"], [True, True, True], session=3, task="Habituation")
    df = get_win_stay_lose_switch_df(pd.concat([a, b, hab]), by="session", min_trials=1)
    assert df["session"].tolist() == [1, 2]
    assert df["win_stay"].tolist() == [1.0, 1.0]  # the first trial of session 2 does not follow session 1


def test_a_point_per_mouse_and_few_trials_give_nan():
    rng = np.random.default_rng(0)
    mice = []
    for name in ("M1", "M2", "M3"):
        choices = rng.choice(["left", "right"], 200).tolist()
        mice.append(trials(choices, rng.random(200) > 0.3, subject=name))
    df = get_win_stay_lose_switch_df(pd.concat(mice), by="subject")
    assert df["subject"].tolist() == ["M1", "M2", "M3"]
    assert ((df[["win_stay", "lose_switch"]] > 0.3) & (df[["win_stay", "lose_switch"]] < 0.7)).all().all()  # chance
    few = get_win_stay_lose_switch_df(mice[0].head(12), by="session", min_trials=10)
    assert np.isnan(few["lose_switch"].iloc[0])


def test_trial_groups_of_each_subject():
    df = pd.concat([trials(["L"] * 100, [True] * 100, subject="A"), trials(["L"] * 50, [True] * 50, subject="B")])
    groups = add_trial_group_column(df, n_groups=10)
    assert groups.groupby("subject")["trial_group"].nunique().tolist() == [10, 10]
    assert groups[groups.subject == "A"]["trial_group"].iloc[:12].tolist() == [1] * 10 + [11, 11]


def test_plot_points_and_trajectory():
    points = pd.DataFrame({"session": [3, 1, 2], "win_stay": [0.8, 0.6, np.nan], "lose_switch": [0.7, 0.4, 0.5]})
    fig, (a, b) = plt.subplots(1, 2)
    win_stay_lose_switch_plot(points, hue="session", ax=a)
    assert [t.get_text() for t in a.get_legend().get_texts()] == ["1", "3"]  # the NaN session is left out
    assert a.get_xlim() == (0, 1) and a.get_ylim() == (0, 1)
    win_stay_lose_switch_plot(points, hue="session", trajectory=True, ax=b)
    assert len(b.collections[0].get_segments()) == 1
    plt.close(fig)


def test_panels(prepared_trials):
    for draw in (p.win_stay_lose_switch_evolution, p.win_stay_lose_switch_by_session):
        fig, ax = plt.subplots()
        draw(FigureData(prepared_trials), ax)
        assert ax.get_title() == "Win-stay / lose-switch"
        plt.close(fig)


def test_many_groups_go_from_dark_to_yellow():
    days = pd.DataFrame(
        {"day": [f"2025-10-{d:02d}" for d in range(1, 31)], "win_stay": 0.7, "lose_switch": np.linspace(0, 1, 30)}
    )
    fig, ax = plt.subplots()
    win_stay_lose_switch_plot(days, hue="day", ax=ax)
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["2025-10-01", "2025-10-30"]
    plt.close(fig)
