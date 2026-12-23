"""
Tables and figures of the overview page of the daily report
(village-report-generator), one function per report cell.

They take the trials of all the subjects of a project, prepared with
preprocessing.prepare (or analyze_df). None of them raises: if something
fails, they return a figure that says what failed (and log the error), so
that one broken cell does not stop the report.

Performance counts timeouts (correct = None) as errors, as in the figures
(see data_format_changes.py).
"""

import functools
import logging
from typing import Callable, Dict, List, Optional, Union

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import seaborn as sns
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

import lecilab_behavior_analysis.data_format_changes as dfc
from lecilab_behavior_analysis.figures.render import PanelProblem
from lecilab_behavior_analysis.metrics.choices import get_bias_evolution_df, get_win_stay_lose_switch_df
from lecilab_behavior_analysis.metrics.occupancy import (
    get_daily_occupancy_percentages,
    get_followers_matrix,
    get_occupancy_heatmap,
    get_start_and_end_of_sessions_df,
)
from lecilab_behavior_analysis.metrics.performance import (
    get_performance_by_trials_in_stage,
    get_performance_in_blocks,
)
from lecilab_behavior_analysis.metrics.sound import choices_by_tone_counts
from lecilab_behavior_analysis.plots.choices import (
    bias_triangle_plot,
    choices_by_tone_counts_plot,
    win_stay_lose_switch_plot,
)
from lecilab_behavior_analysis.plots.occupancy import (
    plot_percentage_of_occupancy_per_day,
    plot_training_times_clock_heatmap,
    plot_transition_network_with_curved_edges,
)
from lecilab_behavior_analysis.plots.training import format_date_axis, plot_table_from_df
from lecilab_behavior_analysis.reports import flags
from lecilab_behavior_analysis.reports.tables import generate_tv_report, usual_values
from lecilab_behavior_analysis.style import (
    DIFFICULTIES,
    Style,
    color,
    difficulty_color,
    group_colors,
    shows,
    stage_colors,
    stage_difficulty_color,
    title,
    use_style,
)

logger = logging.getLogger(__name__)

# cells that failed since the last reset_failed_cells(), for problems_table
_FAILED_CELLS: List[PanelProblem] = []


def failed_cells() -> List[PanelProblem]:
    """The report cells that failed (and showed a message instead) so far."""
    return list(_FAILED_CELLS)


def reset_failed_cells() -> None:
    _FAILED_CELLS.clear()


# ---------------------------------------------------------------------------
# Never raise
# ---------------------------------------------------------------------------
def _plotly_message(title: str, text: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=text, showarrow=False, font=dict(color="firebrick"), xref="paper", yref="paper", x=0.5, y=0.5
    )
    fig.update_layout(title_text=title, xaxis_visible=False, yaxis_visible=False, height=200)
    return fig


def _matplotlib_message(title: str, text: str) -> Figure:
    fig, ax = plt.subplots(figsize=(8, 2))
    ax.text(0.5, 0.5, text, color="firebrick", ha="center", va="center", wrap=True)
    ax.set_title(title)
    ax.set_axis_off()
    return fig


def never_raises(title: str, kind: str) -> Callable:
    """
    Decorator: if the function raises, log the error and return a figure
    (kind "plotly" or "matplotlib") with the message instead.
    """

    def decorate(function: Callable) -> Callable:
        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            try:
                return function(*args, **kwargs)
            except Exception as error:
                logger.warning("Report cell '%s' failed: %s: %s", title, type(error).__name__, error)
                _FAILED_CELLS.append(PanelProblem(title, type(error).__name__, str(error)))
                text = f"Could not generate {title}<br>{type(error).__name__}: {error}"
                if kind == "plotly":
                    return _plotly_message(title, text)
                return _matplotlib_message(title, text.replace("<br>", "\n"))

        return wrapper

    return decorate


def _correct_numeric(df: pd.DataFrame) -> pd.Series:
    return df["correct"].apply(dfc.correct_as_number)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
@never_raises("TV report", "plotly")
def tv_report_table(events_df: pd.DataFrame, sessions_summary_df: pd.DataFrame, hours: int = 24) -> go.Figure:
    """
    Detections, sessions, trials, water and weight of each subject in the last
    hours. The numbers to look at are in orange or red (see flags.py), and a
    line above the table says if a whole box is low.
    """
    if events_df is None or sessions_summary_df is None:
        return _plotly_message("TV report", "No events or sessions summary for this setup")
    report_df, last_date = generate_tv_report(events_df.copy(), sessions_summary_df.copy(), hours)
    since = last_date - pd.Timedelta(hours=hours)
    usual = usual_values(sessions_summary_df, since, hours).reindex(report_df["Subject"])

    colors = pd.DataFrame(None, index=report_df.index, columns=report_df.columns, dtype=object)
    colors["Sessions"] = report_df["Sessions"].map(flags.flag_sessions)
    colors["Water Consumed (μl)"] = report_df["Water Consumed (μl)"].map(flags.flag_water)
    for column, flag, normal in (
        ("Trials", flags.flag_trials, usual["trials"]),
        ("Weight (g)", flags.flag_weight, usual["weight"]),
    ):
        colors[column] = [flag(value, usual_value) for value, usual_value in zip(report_df[column], normal)]

    warnings = _box_warnings(report_df, colors, sessions_summary_df, usual["weight"].to_numpy())
    report_df["Weight (g)"] = report_df["Weight (g)"].map(lambda x: "–" if pd.isna(x) else x)
    table_title = f"TV Report - Last {hours} Hours from {last_date}"
    if warnings:
        table_title += f"<br><sup><b style='color:{flags.RED}'>{'. '.join(warnings)}</b></sup>"
    return plot_table_from_df(report_df, text_colors=colors, note=flags.health_legend(), title=table_title)


def _box_warnings(
    report_df: pd.DataFrame, colors: pd.DataFrame, sessions_summary_df: pd.DataFrame, usual_weight: np.ndarray
) -> List[str]:
    """
    The numbers that are red in every mouse of a box (of 2 mice or more):
    then the problem is probably the box. The same if all of them changed
    their weight, also upwards: that is the scale.
    """
    # the box of each mouse: that of its last session (one box if the summary does not say it)
    boxes = sessions_summary_df.sort_values("date").groupby("subject").last().reindex(columns=["setup"])["setup"]
    boxes = report_df["Subject"].map(boxes).astype(object).fillna("the box")
    weight_change = (report_df["Weight (g)"] / usual_weight - 1).abs()
    warnings = []
    for box, mice in report_df.groupby(boxes):
        if len(mice) < 2:
            continue
        low = [
            name
            for name, column in (("sessions", "Sessions"), ("trials", "Trials"), ("water", "Water Consumed (μl)"))
            if (colors.loc[mice.index, column] == flags.RED).all()
        ]
        if low:
            warnings.append(f"Every mouse of {box} is low in {', '.join(low)}: check the box")
        if (weight_change[mice.index] > flags.SCALE_CHANGE).all():
            warnings.append(f"The weight of every mouse of {box} changed: check the scale")
    return warnings


def trials_by_stage(df: pd.DataFrame) -> pd.DataFrame:
    """Number of trials of each subject in each training stage (stages in order of appearance)."""
    stages = df["current_training_stage"].dropna().unique().tolist()
    table = df.groupby(["subject", "current_training_stage"]).size().unstack(fill_value=0).reset_index()
    return table.reindex(columns=["subject"] + stages)


@never_raises("Trials by Training Stage", "plotly")
def trials_by_stage_table(df: pd.DataFrame) -> go.Figure:
    return plot_table_from_df(trials_by_stage(df), title="Trials by Training Stage")


def last_days(df: pd.DataFrame, n_days: int = 3) -> pd.DataFrame:
    """
    Trials and performance of each subject in the last n_days days with data,
    one column per day ("trials_<day>", "performance_<day>").
    """
    df = df.assign(correct_numeric=_correct_numeric(df))
    table = (
        df.groupby(["subject", "year_month_day"])
        .agg(trials=("trial", "count"), performance=("correct_numeric", "mean"))
        .reset_index()
    )
    days = sorted(table["year_month_day"].unique())[-n_days:]
    table = table[table["year_month_day"].isin(days)]
    table["performance"] = table["performance"].map(lambda x: f"{x:.3f}")
    table = table.pivot(index="subject", columns="year_month_day", values=["trials", "performance"])
    table.columns = [f"{name}_{day}" for name, day in table.columns]
    return table.reset_index()


@never_raises("Trials and Performance of last days", "plotly")
def last_days_table(df: pd.DataFrame, n_days: int = 3) -> go.Figure:
    """
    Trials, performance and preferred side of each subject in the last days.
    The performance goes from red to green, and the few trials and the strong
    side biases are in orange or red (see flags.py).
    """
    table = last_days(df, n_days)
    colors = pd.DataFrame(None, index=table.index, columns=table.columns, dtype=object)
    trials_per_day = df.groupby(["subject", "year_month_day"]).size()
    sides = _left_choices(df)
    for column in [c for c in table.columns if c.startswith("trials_")]:
        day = column.removeprefix("trials_")
        performance, side = f"performance_{day}", f"side_{day}"
        # every mouse did some trials in one of these days; a day without them is a 0
        table[column] = table[column].astype(float).fillna(0).astype(int)
        colors[column] = [
            flags.flag_trials(trials, _usual_trials(trials_per_day, subject, day))
            for subject, trials in zip(table["subject"], table[column])
        ]
        colors[performance] = table[performance].astype(float).map(flags.performance_color)
        table[performance] = table[performance].fillna("–")
        left = sides.reindex([(subject, day) for subject in table["subject"]]).reset_index(drop=True)
        table[side] = [
            "–" if pd.isna(x) else f"{'left' if x >= 0.5 else 'right'} {flags.percent(max(x, 1 - x))}"
            for x in left["left"]
        ]
        colors[side] = [flags.flag_side_bias(x, n) for x, n in zip(left["left"], left["choices"])]
    # no column of sides if there are no choices (Habituation)
    empty = [c for c in table.columns if c.startswith("side_") and (table[c] == "–").all()]

    # names that fit in the header: "trials_28 Nov", "perf._28 Nov"
    def header(column: str) -> str:
        name, _, day = column.partition("_")
        name = name.replace("performance", "perf.")
        return f"{name}_{pd.Timestamp(day):%d %b}" if day else name

    return plot_table_from_df(
        table.drop(columns=empty).rename(columns=header),
        text_colors=colors.drop(columns=empty).rename(columns=header),
        note=flags.performance_legend(),
        title="Trials and Performance of last days",
    )


def _left_choices(df: pd.DataFrame) -> pd.DataFrame:
    """Per subject and day: fraction of the choices to the left, and number of choices."""
    if "first_choice" not in df.columns:
        return pd.DataFrame(columns=["left", "choices"], index=pd.MultiIndex.from_arrays([[], []]), dtype=float)
    choices = df[df["first_choice"].isin(["left", "right"])]
    left = (choices["first_choice"] == "left").groupby([choices["subject"], choices["year_month_day"]])
    return left.agg(left="mean", choices="size")


def _usual_trials(trials_per_day: pd.Series, subject: str, day: str) -> float:
    """Median trials per day of a subject in the 7 days before this one (NaN with little data)."""
    days = trials_per_day[subject]
    ago = (pd.Timestamp(day) - pd.to_datetime(days.index)).days
    before = days[(ago >= 1) & (ago <= 7)]
    return before.median() if len(before) >= flags.MIN_DAYS_FOR_USUAL else np.nan


@never_raises("Panels that could not be generated", "plotly")
def problems_table(problems: Dict[str, List[PanelProblem]]) -> go.Figure:
    """
    The figure panels that failed, e.g. {"NUO003": fig.panel_problems, ...}.
    Shows "All panels were generated" if there are none. To include the
    report cells that failed, add {"Overview": failed_cells()}.
    """
    rows = [
        {"figure": name, "panel": p.panel, "error": p.error, "message": p.message[:200]}
        for name, figure_problems in problems.items()
        for p in figure_problems
    ]
    if not rows:
        return _plotly_message("Panels that could not be generated", "All panels were generated")
    return plot_table_from_df(pd.DataFrame(rows), title="Panels that could not be generated")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
@never_raises("Performance over trials", "plotly")
def performance_over_trials_figure(df: pd.DataFrame, max_points: int = 100, min_window: int = 50) -> go.Figure:
    """
    Performance through the trials of every subject (interactive): a point per
    block of trials, with about max_points points per line and at least
    min_window trials in each (see get_performance_in_blocks), so that neither the noise nor the size of the
    report grow with the number of trials. The trials of each point are shown
    on hover. The buttons switch between one line per mouse and one per mouse
    and difficulty (lighter: easy, darker: hard); click on a mouse in the
    legend to hide it.
    """
    colors = dict(zip(sorted(df["subject"].unique()), group_colors(max(df["subject"].nunique(), 1))))
    fig = go.Figure()

    def add(blocks, subject, name, line_color, visible):
        if blocks.empty:
            return
        # an empty point after each segment, so that no line joins two periods far apart
        blocks = blocks[["segment", "total_trial", "performance", "trials"]]
        pieces = [part for _, segment in blocks.groupby("segment") for part in (segment, blocks.iloc[[0]] * np.nan)]
        blocks = pd.concat(pieces[:-1])
        fig.add_scatter(
            x=blocks["total_trial"].round(),
            y=blocks["performance"].round(1),
            customdata=blocks["trials"],
            hovertemplate="trial %{x}: %{y}% of %{customdata} trials",
            name=name,
            legendgroup=subject,
            line={"color": line_color, "width": 1.5},
            mode="lines",
            visible=visible,
        )

    for subject, trials in df.groupby("subject"):
        add(get_performance_in_blocks(trials, [], max_points, min_window), subject, subject, colors[subject], True)
    n_together = len(fig.data)
    if "difficulty" in df.columns:
        for subject, trials in df.groupby("subject"):
            blocks = get_performance_in_blocks(trials, ["difficulty"], max_points, min_window)
            for difficulty in DIFFICULTIES:
                shade = difficulty_color(colors[subject], difficulty)
                add(blocks[blocks["difficulty"] == difficulty], subject, f"{subject} {difficulty}", shade, False)
    n_split = len(fig.data) - n_together
    if n_split:
        views = {"All trials": [True] * n_together + [False] * n_split}
        views["By difficulty"] = [not v for v in views["All trials"]]
        fig.update_layout(
            updatemenus=[
                {
                    "type": "buttons",
                    "direction": "right",
                    "x": 0,
                    "xanchor": "left",
                    "y": 1.02,
                    "yanchor": "bottom",
                    "buttons": [
                        {"label": label, "method": "update", "args": [{"visible": visible}]}
                        for label, visible in views.items()
                    ],
                }
            ]
        )
    fig.update_layout(xaxis_title="Trial", yaxis_title="Performance (%)", showlegend=True)
    return fig


def subject_colors(subjects) -> Dict[str, str]:
    """A colour per subject (in alphabetical order), the same in every figure of the overview."""
    subjects = sorted(pd.unique(pd.Series(list(subjects)).dropna()))
    return dict(zip(subjects, group_colors(max(len(subjects), 1))))


def last_hours(df: pd.DataFrame, hours: float = 48) -> pd.DataFrame:
    """The trials that started in the last hours before the last trial of df (of any subject)."""
    start = pd.to_numeric(df["TRIAL_START"], errors="coerce")
    return df[start >= start.max() - hours * 3600]


@never_raises("Box occupancy, training times and who follows whom", "matplotlib")
def box_occupancy_figure(df: pd.DataFrame, style: Optional[Union[str, Style]] = None) -> Figure:
    """
    Percentage of each day the box was used, the hours of the day it was
    used, and which mouse used it after which (an arrow from A to B: B
    started a session right after A). style: see style.py (default: the
    active style).
    """
    occupancy = get_start_and_end_of_sessions_df(df)
    with use_style(style):
        fig = plt.figure(figsize=(14, 4), layout="constrained")
        ax_days = fig.add_subplot(1, 3, 1)
        ax_clock = fig.add_subplot(1, 3, 2, projection="polar")
        ax_network = fig.add_subplot(1, 3, 3)
        plot_percentage_of_occupancy_per_day(get_daily_occupancy_percentages(occupancy), ax=ax_days)
        plot_training_times_clock_heatmap(get_occupancy_heatmap(occupancy, window_size=30), ax=ax_clock)
        if occupancy["subject"].nunique() > 1:
            plot_transition_network_with_curved_edges(
                get_followers_matrix(occupancy),
                ax=ax_network,
                node_colors=subject_colors(occupancy["subject"]),
                colorbar_label="times B followed A",
            )
            title(ax_network, "Who follows whom (A \u2192 B)")
        else:
            ax_network.set_axis_off()
    return fig


@never_raises("Strategies of the last hours", "matplotlib")
def strategies_figure(
    df: pd.DataFrame, hours: float = 48, min_trials: int = 10, style: Optional[Union[str, Style]] = None
) -> Figure:
    """
    Win-stay / lose-switch and side / alternation bias of each mouse in the
    last hours (before the last trial of df), a point per mouse with its
    colour of the overview. Habituation is left out; a mouse with fewer than
    min_trials correct (or error) trials has no win-stay (or lose-switch)
    point. style: see style.py (default: the active style).
    """
    recent = last_hours(df, hours)
    if "task" in recent.columns:
        recent = recent[recent["task"] != "Habituation"]
    colors = subject_colors(df["subject"])
    with use_style(style):
        fig, (ax_wsls, ax_bias) = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
        if recent.empty:
            for ax in (ax_wsls, ax_bias):
                ax.text(0.5, 0.5, f"No trials in the last {hours:g} hours", ha="center", va="center")
                ax.set_axis_off()
            return fig
        wsls = get_win_stay_lose_switch_df(recent, by="subject", min_trials=min_trials)
        win_stay_lose_switch_plot(wsls, hue="subject", palette=colors, legend=False, ax=ax_wsls)
        title(ax_wsls, f"Win-stay / lose-switch, last {hours:g} h")
        bias = get_bias_evolution_df(recent.dropna(subset=["roa_choice_numeric"]), groupby=[])
        bias["n_trials"] = bias["subject"].map(recent.groupby("subject")["roa_choice_numeric"].count())
        bias_triangle_plot(bias, hue="subject", palette=colors, legend=False, ax=ax_bias)
        title(ax_bias, f"Bias, last {hours:g} h")
        shown = [s for s in colors if s in set(wsls["subject"]) | set(bias["subject"])]
        handles = [
            plt.Line2D([], [], marker="o", linestyle="", color=colors[s], markeredgecolor="white", markersize=8)
            for s in shown
        ]
        if handles:
            fig.legend(handles, shown, loc="outside right upper", frameon=False, fontsize="small")
    return fig


@never_raises("Performance through the trials of each stage", "matplotlib")
def stage_performance_figure(
    df: pd.DataFrame, bin_size: int = 100, columns: int = 4, style: Optional[Union[str, Style]] = None
) -> Figure:
    """
    Performance against the number of trials done in each training stage
    (bins of bin_size trials), a plot per stage (Habituation left out): the
    mean of the mice (with its 95% confidence interval) in the colour of the
    stage, and each mouse as a thin line (not in the "publication" style).
    style: see style.py (default: the active style).
    """
    table = get_performance_by_trials_in_stage(df, bin_size=bin_size)
    # the last bin of a mouse in a stage can have a few trials (a spike to 0 or 1)
    table = table[table["n_trials"] >= bin_size / 2]
    with use_style(style):
        if table.empty:
            fig, ax = plt.subplots(figsize=(6, 2))
            ax.text(0.5, 0.5, "No trials in a training stage (other than habituation)", ha="center", va="center")
            ax.set_axis_off()
            return fig
        # stages in the order the cohort reached them
        first = df.groupby("current_training_stage")["total_trial"].min()
        stages = sorted(table["current_training_stage"].unique(), key=lambda stage: first.get(stage, np.inf))
        palette = stage_colors(stages)
        mice = subject_colors(table["subject"])
        n_rows = int(np.ceil(len(stages) / columns))
        fig, axs = plt.subplots(
            n_rows,
            min(columns, len(stages)),
            figsize=(3.6 * min(columns, len(stages)), 3 * n_rows),
            layout="constrained",
            sharey=True,
            squeeze=False,
        )
        for ax, stage in zip(axs.flat, stages):
            points = table[table["current_training_stage"] == stage]
            if shows("standard"):
                for subject, mouse in points.groupby("subject"):
                    ax.plot(
                        mouse["trials_in_stage"], mouse["performance"], color=mice[subject], linewidth=0.7, alpha=0.6
                    )
            sns.lineplot(
                data=points,
                x="trials_in_stage",
                y="performance",
                color=palette[stage],
                linewidth=2.5,
                errorbar=("ci", 95),
                ax=ax,
            )
            ax.axhline(0.5, color=color("reference"), linestyle="--", linewidth=0.8)
            ax.set_ylim(0, 1)
            ax.set_xlabel("Trials in this stage")
            ax.set_ylabel("Performance")
            ax.spines[["top", "right"]].set_visible(False)
            n_mice = points["subject"].nunique()
            title(ax, f"{stage} ({n_mice} {'mouse' if n_mice == 1 else 'mice'})", fontsize="small")
        for ax in list(axs.flat)[len(stages) :]:
            ax.set_axis_off()
    return fig


@never_raises("Choices by tones", "matplotlib")
def tone_choices_figure(
    df: pd.DataFrame, difficulty: str = "hard", columns: int = 6, style: Optional[Union[str, Style]] = None
) -> Figure:
    """
    For each mouse, % of left choices from the trials with the fewest to the
    most low tones, and the same for the high tones, in all its hard
    cloud-of-tones trials (see metrics.sound.choices_by_tone_counts). A
    flat line: the mouse does not use that kind of tones. Mice without
    enough hard trials are left out. style: see style.py (default: the
    active style).
    """
    table = choices_by_tone_counts(df, difficulty=difficulty, by="subject")
    with use_style(style):
        if table.empty:
            fig, ax = plt.subplots(figsize=(6, 1.5))
            ax.text(0.5, 0.5, f"No mouse has enough {difficulty} cloud-of-tones trials", ha="center", va="center")
            ax.set_axis_off()
            return fig
        mice = sorted(table["subject"].unique())
        n_columns = min(columns, len(mice))
        n_rows = int(np.ceil(len(mice) / n_columns))
        fig, axs = plt.subplots(
            n_rows, n_columns, figsize=(2.3 * n_columns, 2.2 * n_rows), sharey=True, squeeze=False, layout="constrained"
        )
        for ax, mouse in zip(axs.flat, mice):
            rows = table[table["subject"] == mouse]
            choices_by_tone_counts_plot(rows, ax=ax, legend=False, labels=False)
            ax.spines[["top", "right"]].set_visible(False)
            title(ax, f"{mouse} ({int(rows['trials'].sum() / 2)})", fontsize="small")
        for ax in list(axs.flat)[len(mice) :]:
            ax.set_axis_off()
        for ax in axs[:, 0]:
            ax.set_ylabel("Left choices (%)")
        fig.supxlabel("Number of tones, in the hard trials", fontsize="medium")
        handles, labels = axs.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside right upper", frameon=False, fontsize="small")
    return fig


def daily_trials_and_performance(df: pd.DataFrame, by_difficulty: bool = False) -> pd.DataFrame:
    """Trials, performance and misses of each subject per day and training stage (and difficulty)."""
    df = df.assign(correct_numeric=_correct_numeric(df))
    keys = ["subject", "year_month_day", "current_training_stage"] + (["difficulty"] if by_difficulty else [])
    table = (
        df.groupby(keys)
        .agg(
            trials=("trial", "size"),
            correct=("correct_numeric", "mean"),
            miss_trial=("miss_trial", "mean"),
        )
        .reset_index()
    )
    table["current_training_stage"] = table["current_training_stage"].replace({"not saved": "Habituation"})
    table["day"] = pd.to_datetime(table["year_month_day"])
    return table.sort_values("day")


@never_raises("Trials and performance of the cohort", "matplotlib")
def cohort_trials_and_performance_figure(df: pd.DataFrame, style: Optional[Union[str, Style]] = None) -> Figure:
    """
    Number of trials and performance per day of the whole cohort, by training
    stage; the performance also by difficulty (lighter: easy, darker: hard).
    style: see style.py (default: the active style).
    """
    with use_style(style):
        split = "difficulty" in df.columns
        return _cohort_trials_and_performance(
            daily_trials_and_performance(df), daily_trials_and_performance(df, by_difficulty=True) if split else None
        )


def _cohort_trials_and_performance(table: pd.DataFrame, by_difficulty: Optional[pd.DataFrame] = None) -> Figure:
    """table: a row per mouse, day and stage; by_difficulty: also per difficulty, for the performance."""
    fig, axs = plt.subplots(1, 2, figsize=(12, 3), layout="constrained")
    palette = stage_colors(pd.unique(table["current_training_stage"]))
    sns.lineplot(data=table, x="day", y="trials", hue="current_training_stage", palette=palette, ax=axs[0])
    title(axs[0], "Number of trials per day")
    if by_difficulty is None:
        by_difficulty = table.assign(difficulty="")
    lines = by_difficulty.assign(
        line=by_difficulty["current_training_stage"] + " " + by_difficulty["difficulty"].fillna("").astype(str)
    )
    pairs = lines[["line", "current_training_stage", "difficulty"]].drop_duplicates("line")
    shades = {
        line: (stage_difficulty_color(stage, difficulty) if difficulty in DIFFICULTIES else None) or palette[stage]
        for line, stage, difficulty in pairs.itertuples(index=False)
    }
    sns.lineplot(data=lines, x="day", y="correct", hue="line", palette=shades, ax=axs[1], legend=False)
    title(axs[1], "Correct percentage per day, by difficulty")
    shown = [d for d in DIFFICULTIES if d in set(lines["difficulty"])]
    if len(shown) > 1:
        handles = [plt.Line2D([], [], color=difficulty_color(color("neutral"), d), label=d) for d in shown]
        axs[1].legend(handles=handles, loc="lower right", ncols=len(handles), frameon=False, fontsize="small")
    for ax in axs:
        format_date_axis(ax)
        ax.spines[["top", "right"]].set_visible(False)
    if axs[0].get_legend() is not None:
        # one legend for both plots, outside, so that it does not hide the lines
        handles, labels = axs[0].get_legend_handles_labels()
        axs[0].get_legend().remove()
        fig.legend(handles, labels, loc="outside right upper", frameon=False)
    return fig


__all__ = [
    "never_raises",
    "failed_cells",
    "reset_failed_cells",
    "tv_report_table",
    "trials_by_stage",
    "trials_by_stage_table",
    "last_days",
    "last_days_table",
    "problems_table",
    "performance_over_trials_figure",
    "subject_colors",
    "last_hours",
    "box_occupancy_figure",
    "strategies_figure",
    "stage_performance_figure",
    "daily_trials_and_performance",
    "cohort_trials_and_performance_figure",
    "tone_choices_figure",
]
