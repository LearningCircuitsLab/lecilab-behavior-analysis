"""
The examples of the gallery (gallery.md). Each example is a function that
draws one figure from some of these inputs (the names of its arguments):

- trials: the prepared trials of one mouse (all its history),
- day: its trials of one day,
- summary: the sessions summary of its setup (with the settings of each session),
- events: the events of its setup,
- cohort: the prepared trials of several mice of the project,

and returns the figure (matplotlib, or plotly for interactive ones). They
are drawn from sample_data (see scripts/make_sample_data.py).
make_examples.py runs every example when the documentation is built, saves
its image, and writes gallery.md with the code of each function, so the code
on the page is always the code that drew the image.

To add a plot to the gallery, add a function here with the @example decorator.
"""

from typing import Callable, List, NamedTuple

import pandas as pd


class Example(NamedTuple):
    section: str
    title: str
    description: str
    function: Callable
    interactive: bool = False


EXAMPLES: List[Example] = []


def run(item: Example, **inputs):
    """Draws an example, giving it the inputs it asks for (the names of its arguments)."""
    import inspect

    wanted = inspect.signature(item.function).parameters
    return item.function(**{name: value for name, value in inputs.items() if name in wanted})


def example(section: str, title: str, description: str, interactive: bool = False) -> Callable:
    def register(function: Callable) -> Callable:
        EXAMPLES.append(Example(section, title, description, function, interactive))
        return function

    return register


# the day of the sample data given as "day" (cloud of tones, easy to hard, 4 sessions)
TRAINING_DAY = "2025-11-08"


# ---------------------------------------------------------------------------
# Ready-made figures
# ---------------------------------------------------------------------------
@example("Ready-made figures", "Training history", "Everything about how a mouse trained, in one figure.")
def subject_progress_example(trials, events):
    from lecilab_behavior_analysis.figures import subject_progress

    fig, problems = subject_progress(trials, perf_window=100, events_df=events)
    return fig


@example("Ready-made figures", "Session summary", "One day of a mouse: performance, choices, center port, timing.")
def session_summary_example(trials, day, summary):
    from lecilab_behavior_analysis.figures import session_summary

    fig, problems = session_summary(day, perf_window=50)
    return fig


@example(
    "Ready-made figures",
    "Online plot (in the village)",
    "What happens in a session while the mouse does the task, updated after each trial.",
)
def online_example(day):
    from lecilab_behavior_analysis.plots.online import OnlineSessionFigure

    session = day[day["session"] == day["session"].iloc[0]]
    figure = OnlineSessionFigure()
    figure.update(session)  # in the village: after every trial, with the trials so far
    return figure.fig


# ---------------------------------------------------------------------------
# Training history
# ---------------------------------------------------------------------------
@example("Training history", "Calendar of trials", "Trials per day, as a calendar.")
def calendar_example(trials, day, summary):
    from matplotlib import pyplot as plt

    from lecilab_behavior_analysis.plots import calendar_plot

    daily = trials.groupby("year_month_day").size()
    daily.index = pd.to_datetime(daily.index)
    years = daily.index.year.nunique()
    fig, axes = plt.subplots(years, 1, figsize=(10, 1.6 * years), squeeze=False)
    calendar_plot(daily, list(axes[:, 0]))  # one row per year
    return fig


@example("Training history", "Trials and water per day", "Trials of each session, by training stage, and water.")
def trials_and_water_example(trials, day, summary):
    from matplotlib import pyplot as plt

    from lecilab_behavior_analysis.plots import trials_by_day_stacked_plot, water_by_day_plot

    sessions = (
        trials.groupby(["year_month_day", "session", "current_training_stage"], sort=False)
        .size()
        .reset_index(name="trials")
    )
    sessions["day"] = pd.to_datetime(sessions["year_month_day"])
    water = trials.groupby("year_month_day")["water"].sum()
    water.index = pd.to_datetime(water.index)
    fig, ax = plt.subplots(figsize=(8, 3))
    trials_by_day_stacked_plot(sessions, ax=ax)
    water_by_day_plot(water.sort_index(), ax)
    return fig


@example("Training history", "Time of day of training", "When the mouse was in the box, as a 24-hour clock.")
def training_times_example(trials, day, summary):
    from matplotlib import pyplot as plt

    from lecilab_behavior_analysis.metrics.occupancy import get_occupancy_heatmap, get_start_and_end_of_sessions_df
    from lecilab_behavior_analysis.plots import plot_training_times_clock_heatmap

    occupancy = get_start_and_end_of_sessions_df(trials)
    heatmap = get_occupancy_heatmap(occupancy, window_size=30)
    fig = plt.figure(figsize=(4, 4))
    ax = fig.add_subplot(projection="polar")
    plot_training_times_clock_heatmap(heatmap, ax=ax)
    return fig


@example("Training history", "Performance through training", "Performance (rolling window) through all trials.")
def performance_example(trials, day, summary):
    from matplotlib import pyplot as plt

    from lecilab_behavior_analysis.metrics.performance import get_performance_through_trials
    from lecilab_behavior_analysis.plots import performance_vs_trials_plot

    df = get_performance_through_trials(trials, window=100)
    fig, ax = plt.subplots(figsize=(8, 3))
    performance_vs_trials_plot(df, ax=ax, legend=True)
    return fig


@example(
    "Training history",
    "Performance by difficulty",
    "A point per block of trials, a line per stage and difficulty: lighter for easy, darker for hard. "
    "The size of the blocks adapts to the number of trials.",
)
def performance_by_difficulty_example(trials, day, summary):
    from matplotlib import pyplot as plt

    from lecilab_behavior_analysis.metrics.performance import get_performance_in_blocks
    from lecilab_behavior_analysis.plots import performance_blocks_plot

    df = get_performance_in_blocks(trials)
    fig, ax = plt.subplots(figsize=(8, 3))
    performance_blocks_plot(df, ax=ax)
    return fig


@example(
    "Training history",
    "Performance by trial type",
    "Performance in trials where the correct side repeats or alternates, and by side.",
)
def performance_by_decision_example(trials, day, summary):
    from matplotlib import pyplot as plt

    import lecilab_behavior_analysis.data_format_changes as dfc
    from lecilab_behavior_analysis.metrics.performance import (
        get_performance_by_decision_df,
        get_performance_through_trials,
        get_repeat_or_alternate_performance,
    )
    from lecilab_behavior_analysis.plots import performance_by_decision_plot

    df = get_performance_through_trials(trials, window=100)
    df["correct"] = df["correct"].apply(dfc.correct_as_number)  # timeouts count as errors
    df = get_performance_by_decision_df(get_repeat_or_alternate_performance(df))
    fig, ax = plt.subplots(figsize=(6, 3))
    performance_by_decision_plot(df, ax=ax)
    return fig


@example(
    "Training history",
    "Center port through training",
    "Center pokes per trial and center hold time (mean and 5-95 percentiles), with the time the task required.",
)
def center_port_example(trials, day, summary):
    from matplotlib import pyplot as plt

    from lecilab_behavior_analysis.metrics.timing import add_block_times, add_time_blocks, get_center_hold_df
    from lecilab_behavior_analysis.plots import line_with_pauses_plot, mean_and_ci_by_day_plot

    # about 100 points along the dates (with by="year_month_day" and a day column, a point per day)
    blocks = add_time_blocks(trials)
    holds = add_block_times(get_center_hold_df(blocks, by="block"), blocks)
    fig, ax = plt.subplots(figsize=(8, 3))
    mean_and_ci_by_day_plot(holds, "number_of_pokes", ax=ax, color="tab:green", label="center pokes per trial")
    ax2 = ax.twinx()
    mean_and_ci_by_day_plot(holds, "hold_time", ax=ax2, color="tab:red", label="center hold time (s)")
    line_with_pauses_plot(holds, "required_hold", ax2, "black", label="required", linestyle="--")
    ax2.legend()
    return fig


@example("Training history", "Reaction times by day", "Reaction time and time between trials, mean and 95% CI.")
def reaction_times_example(trials, day, summary):
    from matplotlib import pyplot as plt

    from lecilab_behavior_analysis.metrics.timing import get_reaction_times_by_date_df
    from lecilab_behavior_analysis.plots import mean_and_ci_by_day_plot

    daily = get_reaction_times_by_date_df(trials)
    daily["day"] = pd.to_datetime(daily["year_month_day"])
    fig, ax = plt.subplots(figsize=(8, 3))
    mean_and_ci_by_day_plot(daily, "reaction_time", ax=ax, color="tab:blue", ylog=True, label="reaction time (s)")
    ax2 = ax.twinx()
    mean_and_ci_by_day_plot(
        daily, "time_between_trials", ax=ax2, color="tab:orange", ylog=True, label="time between trials (s)"
    )
    return fig


@example(
    "Training history",
    "Settings and choices, session by session",
    "The proportion of left choices by correct side and difficulty in each session (a psychometric curve per "
    "session, as colours), with some settings of each session above it. One day is framed.",
)
def training_matrix_example(trials, day, summary):
    from matplotlib import pyplot as plt

    from lecilab_behavior_analysis.io.settings import session_settings_table, settings_for_sessions
    from lecilab_behavior_analysis.metrics.choices import get_choices_by_difficulty_matrix
    from lecilab_behavior_analysis.plots import training_matrix_plot

    p_left, n_trials, sessions = get_choices_by_difficulty_matrix(trials)
    table = session_settings_table(summary, "NUO003")  # the settings of each session
    settings = settings_for_sessions(
        table, p_left.columns, ["current_training_stage", "punishment", "hard_trials_on", "reward_amount_ml"]
    )
    fig, ax = plt.subplots(figsize=(10, 4.5))
    training_matrix_plot(p_left, sessions, settings, highlight_day="2025-11-08", ax=ax)
    return fig


# ---------------------------------------------------------------------------
# One session
# ---------------------------------------------------------------------------
@example(
    "One session",
    "Performance through the session",
    "A running window that adapts to the number of trials, by difficulty if there are several.",
)
def session_performance_example(trials, day, summary):
    from matplotlib import pyplot as plt

    from lecilab_behavior_analysis.figures import FigureData
    from lecilab_behavior_analysis.figures.panels import session_performance

    fig, ax = plt.subplots(figsize=(8, 3))
    session_performance(FigureData(day), ax)
    return fig


@example("One session", "Correct responses by side", "Correct and incorrect trials on each side.")
def correct_responses_example(trials, day, summary):
    from matplotlib import pyplot as plt

    from lecilab_behavior_analysis.plots import number_of_correct_responses_plot

    fig, ax = plt.subplots(figsize=(3, 3))
    number_of_correct_responses_plot(day, ax)
    return fig


@example(
    "One session",
    "Repeat or alternate",
    "Performance in trials where the correct side repeats the previous one, or alternates.",
)
def repeat_or_alternate_example(trials, day, summary):
    from matplotlib import pyplot as plt

    import lecilab_behavior_analysis.data_format_changes as dfc
    from lecilab_behavior_analysis.metrics.performance import (
        get_performance_through_trials,
        get_repeat_or_alternate_performance,
        get_repeat_or_alternate_series,
    )
    from lecilab_behavior_analysis.plots import repeat_or_alternate_performance_plot

    df = get_performance_through_trials(day, window=50)
    df["correct"] = df["correct"].apply(dfc.correct_as_number)
    df["repeat_or_alternate"] = get_repeat_or_alternate_series(df.correct_side)
    df = get_repeat_or_alternate_performance(df, window=50)
    fig, ax = plt.subplots(figsize=(8, 3))
    repeat_or_alternate_performance_plot(df, ax)
    return fig


@example("One session", "Center pokes and hold time", "Histograms of the center pokes per trial and their duration.")
def center_histograms_example(trials, day, summary):
    from matplotlib import pyplot as plt

    from lecilab_behavior_analysis.plots import plot_number_of_pokes_histogram, plot_port_holding_time_histogram

    fig, (left, right) = plt.subplots(1, 2, figsize=(7, 3))
    plot_number_of_pokes_histogram(day, port_number=2, ax=left)
    plot_port_holding_time_histogram(day, port_number=2, ax=right)
    return fig


@example("One session", "When each trial started", "Trial number against the time since the session started.")
def trial_start_example(trials, day, summary):
    from matplotlib import pyplot as plt

    from lecilab_behavior_analysis.metrics.timing import adjust_trials_and_time_of_start_to_first_session
    from lecilab_behavior_analysis.metrics.trial_events import add_time_from_session_start
    from lecilab_behavior_analysis.plots import plot_trial_time_of_start

    df = adjust_trials_and_time_of_start_to_first_session(add_time_from_session_start(day.copy()))
    fig, ax = plt.subplots(figsize=(6, 3))
    plot_trial_time_of_start(df, ax=ax)
    return fig


@example(
    "One session",
    "Reaction time and time between trials",
    "Trial by trial through the session, with their distributions on the sides.",
)
def session_timing_example(trials, day, summary):
    from matplotlib import pyplot as plt

    from lecilab_behavior_analysis.plots import time_between_trials_and_reaction_time_plot

    fig, axes = plt.subplots(1, 3, figsize=(9, 3), gridspec_kw={"width_ratios": [1, 6, 1], "wspace": 0})
    time_between_trials_and_reaction_time_plot(day, axes)
    return fig


# ---------------------------------------------------------------------------
# Choices and psychometric curves
# ---------------------------------------------------------------------------
@example(
    "Choices and psychometric curves",
    "Psychometric curve: visual",
    "Left choices against the brightness ratio of the ports (positive: left brighter), with a lapse logistic fit.",
)
def psychometric_visual_example(trials):
    from matplotlib import pyplot as plt

    from lecilab_behavior_analysis.metrics.choices import get_performance_by_difficulty_ratio
    from lecilab_behavior_analysis.plots import psychometric_plot

    # the trials of the visual task with easy to hard stimuli
    visual = trials[trials["current_training_stage"] == "TwoAFC_visual_hard"]
    df = get_performance_by_difficulty_ratio(visual)
    fig, ax = plt.subplots(figsize=(4, 3.5))
    psychometric_plot(df, x="visual_stimulus_ratio", y="first_choice_numeric", ax=ax, valueType="discrete")
    return fig


@example(
    "Choices and psychometric curves",
    "Choices by number of tones",
    "Left choices from the hard trials with the fewest to the most low tones, and high tones. Flat: not used.",
)
def tone_choices_example(trials):
    from matplotlib import pyplot as plt

    from lecilab_behavior_analysis.metrics.sound import choices_by_tone_counts
    from lecilab_behavior_analysis.plots import choices_by_tone_counts_plot

    table = choices_by_tone_counts(trials, difficulty="hard")  # all the hard cloud-of-tones trials
    fig, ax = plt.subplots(figsize=(4, 3.5))
    choices_by_tone_counts_plot(table, ax=ax)
    return fig


@example(
    "Choices and psychometric curves",
    "Psychometric curve: cloud of tones",
    "Left choices against the evidence of the cloud of tones (6 bins), with a lapse logistic fit.",
)
def psychometric_cot_example(day):
    from matplotlib import pyplot as plt

    from lecilab_behavior_analysis.metrics.choices import get_performance_by_difficulty_ratio
    from lecilab_behavior_analysis.plots import psychometric_plot

    cot = day[day["stimulus_modality"] == "auditory-cot"]  # cloud of tones, easy to hard
    df = get_performance_by_difficulty_ratio(cot)
    fig, ax = plt.subplots(figsize=(4, 3.5))
    psychometric_plot(df, x="total_evidence_strength", y="first_choice_numeric", ax=ax, valueType="continue")
    return fig


@example(
    "Choices and psychometric curves",
    "Choices by side and difficulty",
    "Left choices for each correct side and difficulty (when there is no stimulus value to plot against).",
)
def choice_by_difficulty_example(trials, day, summary):
    from matplotlib import pyplot as plt

    from lecilab_behavior_analysis.metrics.trial_events import (
        side_and_difficulty_to_numeric,
        transform_side_choice_to_numeric,
    )
    from lecilab_behavior_analysis.plots import choice_by_difficulty_plot

    df = day[day["task"] != "Habituation"].copy()
    df["first_choice_numeric"] = df["first_choice"].apply(transform_side_choice_to_numeric)
    df["side_difficulty"] = df.apply(side_and_difficulty_to_numeric, axis=1)
    fig, ax = plt.subplots(figsize=(4, 3.5))
    choice_by_difficulty_plot(df, ax=ax)
    return fig


@example(
    "Choices and psychometric curves", "Bias evolution", "Repeat / alternate and left / right bias through training."
)
def bias_evolution_example(trials, day, summary):
    from matplotlib import pyplot as plt

    from lecilab_behavior_analysis.metrics.choices import get_bias_evolution_df
    from lecilab_behavior_analysis.plots import bias_triangle_plot

    df = trials[["subject", "total_trial", "roa_choice_numeric"]].copy()
    group_size = max(len(df) // 40, 1)
    df["trial_group"] = df["total_trial"] // group_size * group_size
    evolution = get_bias_evolution_df(df, groupby="trial_group")
    fig, ax = plt.subplots(figsize=(5, 4))
    bias_triangle_plot(evolution, hue="trial_group", trajectory=True, ax=ax)
    return fig


@example(
    "Choices and psychometric curves",
    "Bias by session or mouse",
    "The bias triangle with a point per session of one day, or per mouse: as the win-stay / lose-switch plot.",
)
def bias_points_example(day, cohort):
    from matplotlib import pyplot as plt

    from lecilab_behavior_analysis.metrics.choices import get_bias_evolution_df
    from lecilab_behavior_analysis.plots import bias_triangle_plot

    fig, (by_session, by_mouse) = plt.subplots(1, 2, figsize=(11, 4))
    bias_triangle_plot(get_bias_evolution_df(day, groupby="session"), hue="session", ax=by_session)
    by_session.set_title("Sessions of one day")
    bias_triangle_plot(get_bias_evolution_df(cohort, groupby=[]), hue="subject", ax=by_mouse)
    by_mouse.set_title("Mice")
    fig.tight_layout()
    return fig


@example(
    "Choices and psychometric curves",
    "Win-stay / lose-switch through training",
    "After a correct trial, does the mouse stay? After an error, does it switch? Through training, dark to yellow.",
)
def win_stay_lose_switch_evolution_example(trials, day, summary):
    from matplotlib import pyplot as plt

    from lecilab_behavior_analysis.metrics.choices import add_trial_group_column, get_win_stay_lose_switch_df
    from lecilab_behavior_analysis.plots import win_stay_lose_switch_plot

    groups = get_win_stay_lose_switch_df(add_trial_group_column(trials, n_groups=20), by="trial_group")
    fig, ax = plt.subplots(figsize=(5, 4))
    win_stay_lose_switch_plot(groups, hue="trial_group", trajectory=True, ax=ax)
    fig.tight_layout()
    return fig


@example(
    "Choices and psychometric curves",
    "Win-stay / lose-switch by session, day or mouse",
    "A point per session of one day, per day of training, or per mouse: the same function, split another way.",
)
def win_stay_lose_switch_points_example(trials, day, cohort):
    from matplotlib import pyplot as plt

    from lecilab_behavior_analysis.metrics.choices import get_win_stay_lose_switch_df
    from lecilab_behavior_analysis.plots import win_stay_lose_switch_plot

    fig, (by_session, by_day, by_mouse) = plt.subplots(1, 3, figsize=(16, 4.2))
    win_stay_lose_switch_plot(get_win_stay_lose_switch_df(day, by="session"), hue="session", ax=by_session)
    by_session.set_title("Sessions of one day")
    days = get_win_stay_lose_switch_df(trials, by="year_month_day")
    win_stay_lose_switch_plot(days, hue="year_month_day", ax=by_day)  # many days: from dark to yellow
    by_day.set_title("Days of one mouse")
    win_stay_lose_switch_plot(get_win_stay_lose_switch_df(cohort, by="subject"), hue="subject", ax=by_mouse)
    by_mouse.set_title("Mice")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Project overview (daily report)
# ---------------------------------------------------------------------------
@example(
    "Project overview",
    "Performance of every mouse",
    "Performance through trials of every mouse of a project (interactive; long histories are grouped).",
    interactive=True,
)
def performance_overview_example(cohort):
    from lecilab_behavior_analysis.reports import overview

    return overview.performance_over_trials_figure(cohort)


@example(
    "Project overview",
    "Table of the last days",
    "Trials, performance and preferred side of each mouse, with the numbers to look at in colour.",
    interactive=True,
)
def last_days_table_example(cohort):
    from lecilab_behavior_analysis.reports import overview

    return overview.last_days_table(cohort, n_days=3)


@example("Project overview", "Trials and performance per day", "Trials and performance of each mouse, day by day.")
def cohort_example(cohort):
    from lecilab_behavior_analysis.reports import overview

    return overview.cohort_trials_and_performance_figure(cohort)


@example(
    "Project overview",
    "Box occupancy and who follows whom",
    "When the box was used, day by day and through the day, and which mouse used it after which.",
)
def box_occupancy_example(cohort):
    from lecilab_behavior_analysis.reports import overview

    return overview.box_occupancy_figure(cohort)


@example(
    "Project overview",
    "Strategies of each mouse",
    "Win-stay / lose-switch and bias in the last 48 hours, a point per mouse.",
)
def strategies_example(cohort):
    from lecilab_behavior_analysis.reports import overview

    return overview.strategies_figure(cohort, hours=48)


@example(
    "Project overview",
    "Performance in each training stage",
    "Performance of the cohort through the trials of each stage: the mean, and each mouse.",
)
def stage_performance_example(cohort):
    from lecilab_behavior_analysis.reports import overview

    return overview.stage_performance_figure(cohort, bin_size=100)


@example(
    "Project overview",
    "Choices by tones, each mouse",
    "Left choices by the number of low and of high tones in the hard trials, a plot per mouse.",
)
def tone_choices_cohort_example(cohort):
    from lecilab_behavior_analysis.reports import overview

    return overview.tone_choices_figure(cohort)


@example(
    "Choices",
    "Which tones push the choice",
    "A number for every frequency and moment of the cloud of tones, with how much data each moment has.",
)
def tone_map_example(trials):
    """
    How many more tones of each frequency played, at each moment of the sound,
    before a left choice than before a right one. The bars above say how many
    trials reached that moment: the sounds are not all the same length, so the
    last bins rest on fewer trials.
    """
    import numpy as np
    from matplotlib import pyplot as plt

    from lecilab_behavior_analysis.metrics.sound import cloud_of_tones_levels
    from lecilab_behavior_analysis.plots import tone_map_plot

    cloud = trials[trials["auditory_stimulus"].astype(str).str.contains("high_tones", na=False)]
    levels, frequencies = cloud_of_tones_levels(cloud["auditory_stimulus"])
    played = np.where(np.isnan(levels), np.nan, levels > 0)  # a tone there or not
    left = (cloud["first_choice"] == "left").to_numpy()
    difference = np.nanmean(played[left], axis=0) - np.nanmean(played[~left], axis=0)
    reached = np.isfinite(levels[:, 0, :]).sum(axis=0)  # trials whose sound had that time bin

    fig, ax = plt.subplots(figsize=(7, 3.2))
    tone_map_plot(
        difference,
        np.arange(levels.shape[2] + 1) - 0.5,  # one bin per tone position
        counts=reached,
        frequencies=frequencies / 1000,
        split=len(frequencies) / 2 - 0.5,  # between the low and the high tones
        ax=ax,
        colorbar=True,
        xlabel="Tone position in the sound",
        value_label="More tones before a left choice",
    )
    return fig
