"""The colours of the tables of the daily report."""

import numpy as np
import pandas as pd
import pytest

from lecilab_behavior_analysis.io.loading import load_project_logs
from lecilab_behavior_analysis.reports import flags, overview
from lecilab_behavior_analysis.reports.flags import GREEN, ORANGE, RED
from lecilab_behavior_analysis.reports.tables import generate_tv_report


@pytest.mark.parametrize(
    "color, expected",
    [
        (flags.flag_water(399), RED),
        (flags.flag_water(450), ORANGE),
        (flags.flag_water(1000), None),
        (flags.flag_sessions(0), RED),
        (flags.flag_sessions(1), ORANGE),
        (flags.flag_trials(99), RED),
        (flags.flag_trials(240, usual=500), RED),  # few for this mouse
        (flags.flag_trials(300, usual=500), ORANGE),
        (flags.flag_trials(300), None),  # a new mouse: only the fixed limits
        (flags.flag_weight(17.9, usual=20), RED),
        (flags.flag_weight(18.5, usual=20), ORANGE),
        (flags.flag_weight(25, usual=20), None),
        (flags.flag_weight(np.nan, usual=20), None),
        (flags.flag_weight(17), None),
        (flags.flag_side_bias(0.2, 100), RED),
        (flags.flag_side_bias(0.7, 100), ORANGE),
        (flags.flag_side_bias(1.0, 5), None),  # few choices
        (flags.flag_side_bias(np.nan, np.nan), None),
        (flags.performance_color(0.3), RED),
        (flags.performance_color(0.95), GREEN),
        (flags.performance_color(np.nan), None),
    ],
)
def test_limits(color, expected):
    assert color == expected


def _logs(today: dict, weight_today=20.0):
    """Two mice with 3 sessions a day during 8 days (400 trials, 1000 ul, 20 g); today: sessions of the last day."""
    rows = []
    for day in range(8):
        for subject in ("A", "B"):
            for hour in range(today.get(subject, 3) if day == 7 else 3):
                date = pd.Timestamp("2026-01-01 08:00") + pd.Timedelta(days=day, hours=hour)
                weight = weight_today if day == 7 else 20.0
                rows.append({"date": date, "subject": subject, "trials": 133, "water": 333.0, "weight": weight})
    summary = pd.DataFrame(rows).assign(setup="village09")
    events = summary[["date", "subject"]].assign(type="START", description="TwoAFC started")
    end = {"date": pd.Timestamp("2026-01-08 12:00"), "subject": "system", "type": "START", "description": "x"}
    return pd.concat([events, pd.DataFrame([end])], ignore_index=True), summary


def _colors(fig) -> pd.DataFrame:
    """The colours of the cells, by subject and column."""
    names = [v.replace("<b>", "").replace("</b>", "") for v in fig.data[0].header.values]
    subjects = [v.replace("<span>", "").replace("</span>", "") for v in fig.data[0].cells.values[0]]
    return pd.DataFrame(dict(zip(names, fig.data[0].cells.font.color)), index=subjects)


def test_a_mouse_that_was_not_seen_stays_in_the_table():
    events, summary = _logs({"A": 0})
    table, _ = generate_tv_report(events, summary)
    assert table["Subject"].tolist() == ["A", "B"]
    fig = overview.tv_report_table(events, summary)
    colors = _colors(fig)
    assert (colors.loc["A", ["Sessions", "Trials", "Water Consumed (μl)"]] == RED).all()
    assert not colors.loc["B"].isin([RED, ORANGE]).any()
    assert "check" not in fig.layout.title.text  # it is one mouse, not the box


def test_the_box_and_the_scale():
    title = overview.tv_report_table(*_logs({"A": 1, "B": 1})).layout.title.text
    assert "Every mouse of village09 is low in trials, water: check the box" in title
    assert "scale" not in title
    # heavier: not a problem of the mice, but of the scale
    assert "check the scale" in overview.tv_report_table(*_logs({}, weight_today=30.0)).layout.title.text


def test_tv_report_does_not_need_the_box():
    events, summary = _logs({"A": 1, "B": 1})
    assert "check the box" in overview.tv_report_table(events, summary.drop(columns="setup")).layout.title.text


def test_last_days_table():
    days = [f"2026-01-0{day}" for day in range(1, 7)]
    frames = []
    for subject, per_day in (("A", [400] * 5 + [0]), ("B", [400] * 5 + [160])):
        for day, n in zip(days, per_day):
            frames.append(pd.DataFrame({"subject": subject, "year_month_day": day, "trial": range(n)}))
    df = pd.concat(frames, ignore_index=True)
    df["correct"] = df["trial"] % 10 > 0
    df["first_choice"] = np.where(df["trial"] % 5 > 0, "left", "right")
    fig = overview.last_days_table(df, n_days=2)
    colors = _colors(fig)
    assert colors["trials<br>06 Jan"].tolist() == [RED, RED]  # no trials; under half of the usual
    assert "05 Jan" in colors.columns[1] and colors.iloc[1, 1] not in (RED, ORANGE)
    assert colors["perf.<br>06 Jan"].tolist()[1] == GREEN
    assert colors["side<br>05 Jan"].tolist() == [RED, RED]  # 80% to the left
    assert any("left 80%" in str(cell) for column in fig.data[0].cells.values for cell in column)
    # Habituation: no choices, no column
    fig = overview.last_days_table(df.assign(first_choice=None), n_days=2)
    assert not any("side" in name for name in fig.data[0].header.values)


def test_the_summary_says_the_box_of_each_session(tmp_path):
    for setup in ("village01", "village02"):
        folder = tmp_path / "project" / setup
        folder.mkdir(parents=True)
        (folder / "events.csv").write_text("date;type;subject;description\n2026-01-01 10:00:00;START;A;x\n")
        # the first session is in the files of both boxes
        rows = f"2026-01-01 10:00:00;A;5\n2026-01-02 10:00:00;{setup};5\n"
        (folder / "sessions_summary.csv").write_text("date;subject;trials\n" + rows)
    _, summary, _ = load_project_logs("project", root=tmp_path)
    assert len(summary) == 3
    assert summary.set_index("subject").loc["village02", "setup"] == "village02"
