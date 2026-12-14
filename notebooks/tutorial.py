import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md(r"""
    # Analysing Training Village data with lecilab-behavior-analysis

    This notebook goes through the main analyses of the package, from the
    data saved by the village to the figures of the daily reports:

    1. load the trials of a mouse and prepare them,
    2. a first look: trials and performance per day,
    3. the ready-made figures (training history, one session),
    4. psychometric curves and their fit,
    5. win-stay / lose-switch, by session, through training and by mouse,
    6. the settings of each session, and how they changed through training,
    7. your own figure, made of panels,
    8. styles: for a paper, or with every number.

    Before them, section 0 shows how to find which mice trained, when and on what.

    It runs on the sample data of the package (`sample_data`: four mice of
    the project COT_cannula_data, their first three months of training,
    from habituation to the multisensory task). To use your data, set
    `USE_SAMPLE_DATA` to `False` and choose the project and mice in the next cell.

    Open it with `marimo edit notebooks/tutorial.py` (from the root of the
    repository). Every plot of the package, with its code, is in the
    [gallery](https://learningcircuitslab.github.io/lecilab-behavior-analysis/gallery.html).
    """)
    return


@app.cell
def _():
    # where the data is: the sample data of the package, or a project of the data folder
    USE_SAMPLE_DATA = True
    PROJECT = "COT_cannula_data"  # a folder of the data folder (lecilab_behavior_analysis.io.server.get_outpath)
    MOUSE = "NUO003"  # the mouse of the figures
    MICE = ["NUO001", "NUO002", "NUO003", "NUO009"]  # the mice compared in section 5
    return MICE, MOUSE, PROJECT, USE_SAMPLE_DATA


@app.cell
def _(mo):
    mo.md(r"""
    ## 0. Find the data: who trained, when, and on what

    The village saves a line per session in the `sessions_summary.csv` of each
    setup, with its trials and all its settings, including the training stage
    and the notes written by hand (e.g. injections). `load_sessions_summaries`
    puts those of every project together, and `subjects_overview` makes a table
    with one row per mouse. They are small, so no trial needs to be downloaded.

    Here they are read from the sample data. With access to the cluster, read
    them from there, with the names of the files, which also tell the project
    of each mouse and the size of its data:

    ```python
    from lecilab_behavior_analysis.io.server import download_subjects
    from lecilab_behavior_analysis.io.sessions import list_cluster_sessions

    overview = subjects_overview(load_sessions_summaries(), list_cluster_sessions(), since="2026-07-25")
    # then copy the trials of the mice you want to the data folder of this computer
    download_subjects({"COT_cannula_GAD2_data": ["NUO057", "NUO060"]})
    ```
    """)
    return


@app.cell
def _(mo):
    from lecilab_behavior_analysis.io.sessions import load_sessions_summaries, subjects_overview

    _summaries = load_sessions_summaries(root=mo.notebook_dir().parent / "sample_data", cluster=False)
    subjects_overview(_summaries)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Load and prepare the trials

    The village saves one row per trial in
    `<data folder>/<project>/sessions/<mouse>/<mouse>.csv`.
    `load_project_trials` reads it and **prepares** it (`preprocessing.prepare`):
    it reads old and new data formats the same way (see
    `data_format_changes.py`) and adds every column the analyses use: the
    day (`year_month_day`), the trial number through training (`total_trial`),
    the first choice, misses, early pokeouts, reaction times, center holds...
    It also adds the performance through trials (`performance_w`).
    """)
    return


@app.cell
def _(MOUSE, PROJECT, USE_SAMPLE_DATA, mo):
    import pandas as pd

    from lecilab_behavior_analysis.io.loading import load_project_logs, load_project_trials

    # the data folder: sample_data (next to this notebook), or the one of this computer (None)
    root = mo.notebook_dir().parent / "sample_data" if USE_SAMPLE_DATA else None
    trials = load_project_trials(PROJECT, [MOUSE], root=root)
    # the events and the sessions summaries of the setups (with the settings of each session)
    events, summary, _ = load_project_logs(PROJECT, root=root)
    mo.md(
        f"**{len(trials)} trials** of {MOUSE}, from {trials['date'].min():%Y-%m-%d} to {trials['date'].max():%Y-%m-%d}"
    )
    return events, load_project_trials, pd, root, summary, trials


@app.cell
def _(trials):
    trials[
        [
            "date",
            "session",
            "trial",
            "current_training_stage",
            "correct_side",
            "first_choice",
            "correct",
            "reaction_time",
        ]
    ].head()
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. A first look: trials and performance per day

    Timeouts (`correct` empty) count as errors in the performance
    (`data_format_changes.correct_as_number`).
    """)
    return


@app.cell
def _(trials):
    import lecilab_behavior_analysis.data_format_changes as dfc

    _per_day = trials.assign(correct_number=trials["correct"].apply(dfc.correct_as_number))
    per_day = _per_day.groupby("year_month_day").agg(
        trials=("trial", "size"),
        sessions=("session", "nunique"),
        performance=("correct_number", lambda c: round(c.mean() * 100, 1)),
        stages=("current_training_stage", lambda s: ", ".join(sorted(s.unique()))),
    )
    per_day
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. The ready-made figures

    `figures.subject_progress` is the training history of the daily report:
    calendar, training times, performance, trials and water per day,
    performance by trial type, bias, win-stay / lose-switch, center port,
    reaction times, and engagement (from the events of the setup). Each
    panel that cannot be drawn shows why instead of stopping the figure;
    `problems` lists them.
    """)
    return


@app.cell
def _(events, trials):
    from lecilab_behavior_analysis.figures import session_summary, subject_progress

    history, problems = subject_progress(trials, perf_window=100, events_df=events)
    history
    return problems, session_summary


@app.cell
def _(problems):
    problems  # the panels that could not be drawn (none, hopefully)
    return


@app.cell
def _(mo, trials):
    day_picker = mo.ui.dropdown(options=sorted(trials["year_month_day"].unique()), value="2025-11-08", label="Day")
    mo.md(f"""
    `figures.session_summary` is one day: performance, choices, center
    port, timing, and a psychometric panel per stimulus modality.

    {day_picker}
    """)
    return (day_picker,)


@app.cell
def _(day_picker, session_summary, trials):
    day = trials[trials["year_month_day"] == day_picker.value]
    _figure, _ = session_summary(day, perf_window=50)
    _figure
    return (day,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Psychometric curves

    `get_performance_by_difficulty_ratio` adds, for each trial, the value of
    its stimulus (`visual_stimulus_ratio`: brightness ratio of the ports,
    positive when the left one is brighter; `total_evidence_strength` for the
    cloud of tones) and the first choice as a number (1 left, 0 right).
    `psychometric_plot` draws the choices and a lapse logistic fit;
    `psychometric_curve_fitting_params` gives the parameters of that same fit
    (on the log of the brightness ratio, as the plot).
    """)
    return


@app.cell
def _(trials):
    from matplotlib import pyplot as plt

    from lecilab_behavior_analysis.metrics.choices import get_performance_by_difficulty_ratio
    from lecilab_behavior_analysis.models.psychometric import psychometric_curve_fitting_params
    from lecilab_behavior_analysis.plots import psychometric_plot

    # the trials of the visual task with easy to hard stimuli
    visual = get_performance_by_difficulty_ratio(trials[trials["current_training_stage"] == "TwoAFC_visual_hard"])
    _fig, _ax = plt.subplots(figsize=(4, 3.5))
    if len(visual):
        psychometric_plot(visual, x="visual_stimulus_ratio", y="first_choice_numeric", ax=_ax, valueType="discrete")
        _, (lapse_left, lapse_right, slope, bias) = psychometric_curve_fitting_params(
            visual, x="visual_stimulus_ratio", y="first_choice_numeric", valueType="discrete"
        )
        print(f"lapses: left {lapse_left:.2f}, right {lapse_right:.2f}; slope {slope:.2f}; bias (log ratio) {bias:.2f}")
    _fig
    return (plt,)


@app.cell
def _(mo):
    mo.md(r"""
    ### Which tones does the mouse use?

    In the cloud of tones, `choices_by_tone_counts` gives how often the mouse
    goes left from the hard trials with the fewest to the most low tones, and
    the same for the high tones (within each rewarded side, then averaged). A
    kind of tones that the mouse ignores gives a flat line. For weights per
    frequency or per moment of the sound, see `models.kernels`.
    """)
    return


@app.cell
def _(plt, trials):
    from lecilab_behavior_analysis.metrics.sound import choices_by_tone_counts
    from lecilab_behavior_analysis.plots import choices_by_tone_counts_plot

    tone_table = choices_by_tone_counts(trials, difficulty="hard")
    _fig, _ax = plt.subplots(figsize=(4, 3.5))
    choices_by_tone_counts_plot(tone_table, ax=_ax)
    _fig
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. Win-stay / lose-switch

    After a correct trial, does the mouse choose the same side again
    (win-stay)? After an error, does it choose the other side
    (lose-switch)? `get_win_stay_lose_switch_df` gives both probabilities
    for each group of trials: `by="session"` (a point per session),
    `by="subject"` (a point per mouse, with the trials of several mice),
    `by="year_month_day"`, or `by="trial_group"` (through training, after
    `add_trial_group_column`). `win_stay_lose_switch_plot` draws them in
    the square: chance is 0.5, and the strategy is on the top right. The
    third plot loads the trials of several mice to compare them.
    """)
    return


@app.cell
def _(MICE, PROJECT, day, load_project_trials, plt, root, trials):
    from lecilab_behavior_analysis.metrics.choices import add_trial_group_column, get_win_stay_lose_switch_df
    from lecilab_behavior_analysis.plots import win_stay_lose_switch_plot

    _fig, (_by_session, _through_training, _by_mouse) = plt.subplots(1, 3, figsize=(15, 4))
    # a point per session of the day
    win_stay_lose_switch_plot(get_win_stay_lose_switch_df(day, by="session"), hue="session", ax=_by_session)
    # through training: 20 groups of trials, from dark to yellow
    _groups = get_win_stay_lose_switch_df(add_trial_group_column(trials, n_groups=20), by="trial_group")
    win_stay_lose_switch_plot(_groups, hue="trial_group", trajectory=True, ax=_through_training)
    # a point per mouse
    _mice = load_project_trials(PROJECT, MICE, root=root)
    win_stay_lose_switch_plot(get_win_stay_lose_switch_df(_mice, by="subject"), hue="subject", ax=_by_mouse)
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(mo):
    mo.md(r"""
    **The bias triangle works the same way.** `get_bias_evolution_df`
    gives, for each group, how often the mouse alternated
    (`alternating_bias`) and repeated to the right minus to the left
    (`left_right_bias`); `bias_triangle_plot` draws a point per group
    (or a trajectory). A mouse that chooses at random is in the circle.

    **The cohort, as in the overview of the daily report.**
    `reports.overview` has the cells of the overview tab: the strategies
    of each mouse in the last 48 hours, the performance of the cohort
    through the trials of each training stage, and when the box was used,
    with who follows whom (an arrow from A to B: B started a session right
    after A). Each mouse has the same colour in all of them.
    """)
    return


@app.cell
def _(MICE, PROJECT, load_project_trials, root):
    from lecilab_behavior_analysis.reports import overview

    cohort = load_project_trials(PROJECT, MICE, root=root, window=50)
    overview.strategies_figure(cohort, hours=48)
    return cohort, overview


@app.cell
def _(cohort, overview):
    overview.stage_performance_figure(cohort, bin_size=100)
    return


@app.cell
def _(cohort, overview):
    overview.box_occupancy_figure(cohort)
    return


@app.cell
def _(mo):
    mo.md(r"""
    **The online plot.** While a mouse does the task, the village shows
    `plots.online.OnlineSessionFigure`, updated after every trial with the
    raw trials of the session so far. Here it is with one session of the
    chosen day, as it looked at its last trial.
    """)
    return


@app.cell
def _(day):
    from lecilab_behavior_analysis.plots.online import OnlineSessionFigure

    _online = OnlineSessionFigure()
    _online.update(day[day["session"] == day["session"].iloc[0]])
    _online.fig
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 6. The settings of each session

    The village saves the settings of every session (training stage,
    difficulties, punishment, reward...) in the `settings` column of the
    `sessions_summary.csv` of each setup. `io.settings.session_settings_table`
    makes a table with one row per session; `changing_settings` lists those
    that changed at some point.
    """)
    return


@app.cell
def _(MOUSE, summary):
    from lecilab_behavior_analysis.io import settings as session_settings

    settings_table = session_settings.session_settings_table(summary, MOUSE)
    changing = session_settings.changing_settings(settings_table)
    settings_table[["date", "task"] + changing]
    return changing, session_settings, settings_table


@app.cell
def _(mo, session_settings, settings_table):
    # the settings of one session, the changes since the previous session first
    _row = 3
    _text = session_settings.format_session_settings(
        session_settings.row_settings(settings_table.iloc[_row]),
        previous=session_settings.row_settings(settings_table.iloc[_row - 1]),
        title=f"NUO003, session of {settings_table['date'].iloc[_row]}",
    )
    mo.md(f"```text\n{_text}\n```")
    return


@app.cell
def _(changing, mo):
    setting_picker = mo.ui.multiselect(
        options=changing,
        value=[n for n in ("current_training_stage", "punishment", "hard_trials_on") if n in changing],
        label="Settings to show",
    )
    mo.md(f"""
    **How the settings and the choices changed, session by session.**
    `metrics.choices.get_choices_by_difficulty_matrix` gives the proportion
    of left choices by correct side and difficulty in each session (a
    psychometric curve per session); `plots.training_matrix_plot` draws it
    with the chosen settings as rows above it.

    {setting_picker}
    """)
    return (setting_picker,)


@app.cell
def _(day_picker, plt, session_settings, setting_picker, settings_table, trials):
    from lecilab_behavior_analysis.metrics.choices import get_choices_by_difficulty_matrix
    from lecilab_behavior_analysis.plots import training_matrix_plot

    p_left, n_trials, sessions = get_choices_by_difficulty_matrix(trials)
    _rows = session_settings.settings_for_sessions(settings_table, p_left.columns, list(setting_picker.value))
    _fig, _ax = plt.subplots(figsize=(10, 4.5))
    training_matrix_plot(p_left, sessions, _rows, highlight_day=day_picker.value, ax=_ax)
    _fig
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 7. Your own figure, made of panels

    The ready-made figures are layouts of **panels**: small functions that
    draw one plot from the prepared trials (`data.df`). A panel lists the
    columns it needs, and raises `NotApplicable` when there is nothing to
    show. `render` draws a layout and never stops because of one panel.
    """)
    return


@app.cell
def _(pd, trials):
    from lecilab_behavior_analysis.figures import FigureData, Layout, Row, panel, render
    from lecilab_behavior_analysis.figures import panels as p

    @panel("trials per day", needs={"year_month_day"})
    def trials_per_day(data, ax):
        _counts = data.df.groupby("year_month_day").size()
        ax.bar(pd.to_datetime(_counts.index), _counts.values)
        ax.set_ylabel("Trials")

    _layout = Layout(
        [Row([(p.subject_summary, 1), (trials_per_day, 2)]), Row([(p.subject_performance, 1)])], width=12, height=6
    )
    own_figure, _ = render(_layout, FigureData(trials, perf_window=100))
    own_figure
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 8. Styles

    Every figure can be drawn in another style: `"report"` (the default),
    `"publication"` (only the data, colour-blind-safe colours, fonts for a
    paper) or `"full"` (also the number of trials of each point and the
    fitted parameters), with any palette (`"default"`, `"colorblind"`,
    `"grayscale"`). Each training stage has the colour of its modality.
    `set_style` changes the style of everything after it.
    """)
    return


@app.cell
def _(day, session_summary):
    from lecilab_behavior_analysis.style import get_style

    _figure, _ = session_summary(day, perf_window=50, style=get_style("full", palette="colorblind"))
    _figure
    return


@app.cell
def _(mo):
    DOCS = "https://learningcircuitslab.github.io/lecilab-behavior-analysis"
    mo.md(rf"""
    ## Where next

    - The [gallery]({DOCS}/gallery.html): every plot, with its code.
    - [Styles]({DOCS}/styles.html): the styles and palettes, and how to use them in your plots.
    - The [API]({DOCS}/api_index.html): every function, by topic
      (`io`, `preprocessing`, `metrics`, `models`, `plots`, `figures`, `reports`).
    - `data_format_changes.py`: how old and new data formats are read.
    """)
    return


if __name__ == "__main__":
    app.run()
