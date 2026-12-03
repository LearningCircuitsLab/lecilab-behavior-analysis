"""The online plot (plots/online.py): drawn from the raw trials of a session, updated after each trial."""

import time

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt

from lecilab_behavior_analysis.metrics.choices import get_win_stay_lose_switch_df
from lecilab_behavior_analysis.plots.online import (
    CORRECT,
    EARLY,
    ERROR,
    TIMEOUT,
    OnlineSessionFigure,
    online_trials_table,
    trial_row,
    win_stay_lose_switch,
)


def raw_session(n: int = 120, seed: int = 0) -> pd.DataFrame:
    """Trials as the task saves them (Task.session_df), with every outcome."""
    rng = np.random.default_rng(seed)
    rows = []
    for trial in range(1, n + 1):
        start = 1000.0 + 10 * trial
        side = rng.choice(["left", "right"])
        kind = rng.choice([CORRECT, ERROR, TIMEOUT, EARLY], p=[0.6, 0.25, 0.05, 0.1])
        stimulus = [start + 2] if kind != EARLY else np.nan
        chosen = side if kind == CORRECT else ("right" if side == "left" else "left")
        poke = [start + 3] if kind in (CORRECT, ERROR) else np.nan
        rows.append(
            {
                "trial": trial,
                "TRIAL_START": start,
                "TRIAL_END": start + 8,
                "current_training_stage": "TwoAFC_visual_hard",
                "stimulus_modality": rng.choice(["visual", "auditory-cot"]),
                "correct_side": side,
                "difficulty": rng.choice(["easy", "medium", "hard"]),
                "correct": {CORRECT: True, ERROR: False, TIMEOUT: None, EARLY: False}[kind],
                "STATE_stimulus_state_START": stimulus,
                "Port1In": poke if chosen == "left" else np.nan,
                "Port3In": poke if chosen == "right" else np.nan,
                "water": 3 if kind == CORRECT else 0,
                "holding_time": 0.3,
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_outcomes_and_choices():
    base = {"correct_side": "left", "STATE_stimulus_state_START": [10.0], "Port1In": [11.0], "Port3In": [9.0]}
    assert trial_row({**base, "correct": True})["outcome"] == CORRECT
    assert trial_row({**base, "correct": True})["choice"] == "left"  # the poke before the stimulus does not count
    assert trial_row({**base, "correct": "False"})["outcome"] == ERROR  # text, as in a csv
    timeout = trial_row({**base, "correct": None, "Port1In": np.nan})
    assert timeout["outcome"] == TIMEOUT and timeout["choice"] is None
    assert trial_row({**base, "correct": False, "STATE_stimulus_state_START": np.nan})["outcome"] == EARLY
    # habituation: no correct side, the side the mouse went to
    habituation = trial_row({"correct": True, "Port3In": "[5.0, 6.0]", "Port1In": "[7.0]"})
    assert habituation["choice"] == "right" and np.isnan(habituation["correct"])


def test_win_stay_lose_switch_as_the_reports():
    table = online_trials_table(raw_session(300))
    win_stay, lose_switch, _, _ = win_stay_lose_switch(table["choice"], table["correct"])
    prepared = pd.DataFrame(
        {"subject": "m", "session": 1, "first_choice": table["choice"], "correct": table["correct"]}
    )
    reports = get_win_stay_lose_switch_df(prepared, by="session").iloc[0]
    assert win_stay == pytest.approx(reports["win_stay"]) and lose_switch == pytest.approx(reports["lose_switch"])


def test_only_new_trials_are_read():
    session = raw_session(60)
    figure = OnlineSessionFigure()
    figure.update(session.head(30))
    first_rows = figure.table.iloc[:30].copy()
    figure.update(session.head(31))
    assert len(figure.table) == 31
    pd.testing.assert_frame_equal(figure.table.iloc[:30], first_rows)
    # a new session starts again
    figure.update(raw_session(5, seed=1).assign(TRIAL_START=lambda d: d["TRIAL_START"] + 1e6))
    assert len(figure.table) == 5


def test_every_panel_is_drawn():
    session = raw_session(150)
    figure = OnlineSessionFigure(last_trials=50)
    for n in (0, 1, 2, 10, 150):
        figure.update(session.head(n))
        figure.fig.canvas.draw()
        assert [t.get_text() for t in figure._problems.values() if t.get_text()] == []
    assert figure.ax_strip.get_xlim() == (100.5, 150.5)
    assert "150" in figure.title.get_text()


def test_habituation_and_old_data():
    session = raw_session(20).drop(columns=["correct_side", "difficulty", "STATE_stimulus_state_START"])
    session["correct"] = True
    figure = OnlineSessionFigure()
    figure.update(session)
    figure.fig.canvas.draw()
    assert [t.get_text() for t in figure._problems.values() if t.get_text()] == []
    assert "not used in habituation" in figure.ax_wsls._habituation_text.get_text()


def test_a_broken_panel_says_why():
    figure = OnlineSessionFigure()
    figure._draw_sides = lambda table, habituation: 1 / 0
    figure.update(raw_session(10))
    assert "ZeroDivisionError" in figure._problems["sides"].get_text()
    assert figure._problems["strip"].get_text() == ""


def test_updates_do_not_get_slower():
    session = raw_session(600)
    figure = OnlineSessionFigure()
    figure.update(session.head(500))

    def update_time(n):
        start = time.perf_counter()
        figure.update(session.head(n))
        return time.perf_counter() - start

    late = np.median([update_time(n) for n in range(501, 511)])
    # only the new trial is read: an update is cheap even after 500 trials
    assert late < 0.25
