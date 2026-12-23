"""Plots of performance: through trials, by side, repeat or alternate, by decision."""

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import lecilab_behavior_analysis.data_format_changes as dfc
from lecilab_behavior_analysis.common import column_checker
from lecilab_behavior_analysis.style import (
    DIFFICULTIES,
    color,
    difficulty_color,
    group_colors,
    modality_color,
    shows,
    stage_colors,
    stage_difficulty_color,
)


def hue_colors(values, hue: str) -> dict:
    """
    A colour per value of hue, from the active style: training stages and
    modalities have their own colours; other columns get the group colours.
    """
    values = list(dict.fromkeys(values))
    if hue == "current_training_stage":
        return stage_colors(values)
    if hue == "stimulus_modality":
        return {v: modality_color(v) for v in values}
    return dict(zip(values, group_colors(len(values))))


def performance_vs_trials_plot(df: pd.DataFrame, ax: plt.Axes = None, **kwargs) -> plt.Axes:
    """
    Plot the performance vs the number of trials, coloured by hue (default:
    training stage, with the colours of the style; palette: a list or a dict
    of colours instead).
    """
    # check if the dataframe has the necessary columns
    column_checker(df, required_columns={"total_trial", "performance_w"})

    if ax is None:
        ax = plt.gca()

    # if there is no "current_training_stage" column, generate a fake one
    if "current_training_stage" not in df.columns:
        df["current_training_stage"] = "All"

    if "hue" in kwargs:
        hue = kwargs["hue"]
    else:
        hue = "current_training_stage"
    if "palette" in kwargs and isinstance(kwargs["palette"], dict):
        palette = kwargs["palette"]
    elif "palette" in kwargs:
        palette = dict(zip(pd.unique(df[hue]), kwargs["palette"]))
    else:
        palette = hue_colors(pd.unique(df[hue]), hue)

    # Sort data by trial number to ensure proper line plotting
    df_sorted = df.sort_values("total_trial").reset_index(drop=True)

    # Find break points where hue column changes
    hue_changes = df_sorted[hue] != df_sorted[hue].shift(1)
    break_indices = df_sorted[hue_changes].index.tolist()

    # Add start and end indices for completeness
    if 0 not in break_indices:
        break_indices.insert(0, 0)
    break_indices.append(len(df_sorted))

    # Keep track of which hue values have been labeled
    labeled_hues = set()

    # Plot segments between hue changes
    for i in range(len(break_indices) - 1):
        start_idx = break_indices[i]
        end_idx = break_indices[i + 1]
        segment = df_sorted.iloc[start_idx:end_idx]

        if len(segment) > 0:
            hue_value = segment[hue].iloc[0]

            # Only label the first occurrence of each hue value
            label = hue_value if hue_value not in labeled_hues else ""
            if hue_value not in labeled_hues:
                labeled_hues.add(hue_value)

            if len(segment) > 1:
                ax.plot(segment["total_trial"], segment["performance_w"], color=palette[hue_value], label=label)
            else:
                # Single point - plot as scatter
                ax.scatter(segment["total_trial"], segment["performance_w"], color=palette[hue_value], label=label)
    if "session_changes" in kwargs and len(kwargs["session_changes"]) > 1:
        for sc in kwargs["session_changes"][1:]:
            tt = df.loc[sc]["total_trial"]
            ax.axvline(tt, linestyle="--", color=color("reference"))
    # ax.set_xlim(left=0)
    if "ylim" in kwargs:
        ax.set_ylim(kwargs["ylim"])
    ax.set_xlabel("Trial number")
    ax.set_ylabel("Performance")
    # horizontal line at 50%
    ax.axhline(50, linestyle="--", color=color("reference"))
    # remove box
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Add legend for the different hue values
    handles, labels = ax.get_legend_handles_labels()
    if handles:  # Only create legend if there are handles
        ax.legend()

    if "legend" in kwargs:
        if kwargs["legend"] is False:
            legend = ax.get_legend()
            if legend:
                legend.remove()

    return ax


def performance_blocks_plot(
    df: pd.DataFrame, ax: plt.Axes = None, hue: str = "current_training_stage", legend=True, **kwargs
) -> plt.Axes:
    """
    Performance against the number of trials, a point per block of trials
    (from get_performance_in_blocks) or a running window (from
    get_running_performance, better with marker=""), and a line per hue (training stage,
    modality...). If the blocks are also split by difficulty, a line for each:
    the colour of the hue, lighter for easy and darker for hard.
    legend: True, False, or "difficulty" (without the values of hue, if they
    are in the legend of another panel). kwargs: for the lines (e.g. color, to
    use a single one; linewidth, marker, label).
    """
    column_checker(df, required_columns={"total_trial", "performance", "segment"})
    if ax is None:
        ax = plt.gca()
    keys = [c for c in (hue, "difficulty") if c in df.columns]
    base = hue_colors(df[hue], hue) if hue in df.columns else {}
    style = {"linewidth": 1.2, "marker": "o", "markersize": 2.5, **kwargs}
    for _, line in df.groupby(keys + ["segment"], sort=False):
        value = line[hue].iloc[0] if hue in df.columns else None
        line_color = base.get(value, color("neutral"))
        if "difficulty" in df.columns:
            difficulty = line["difficulty"].iloc[0]
            if hue != "current_training_stage":
                line_color = difficulty_color(line_color, difficulty)
            else:  # the colours of the stages have a shade of their own
                line_color = stage_difficulty_color(str(value), difficulty) or difficulty_color(line_color, difficulty)
        ax.plot(line["total_trial"], line["performance"], **{"color": line_color, **style})
    if not any(line.get_gid() == "chance" for line in ax.lines):
        ax.axhline(50, linestyle="--", color=color("reference"), gid="chance")
    ax.set_xlabel("Trial number")
    ax.set_ylabel("Performance")
    ax.spines[["top", "right"]].set_visible(False)
    if legend:
        handles = [line for line in ax.lines if not line.get_label().startswith("_")][:1]
        if len(base) > 1 and legend != "difficulty":
            handles += [Line2D([], [], color=c, label=v) for v, c in base.items()]
        shown = [d for d in DIFFICULTIES if "difficulty" in df.columns and d in set(df["difficulty"])]
        if len(shown) > 1:
            handles += [Line2D([], [], color=difficulty_color(color("neutral"), d), label=d) for d in shown]
        if handles:
            lowest = min([50, *(y for line in ax.lines for y in line.get_ydata())])
            ax.set_ylim(lowest - 8 * (1 + int(np.ceil(len(handles) / 4))), 103)  # room for the legend
            ax.legend(handles=handles, loc="lower right", ncols=min(len(handles), 4), fontsize="small", frameon=False)
    return ax


def _correct_as_bool(df: pd.DataFrame) -> pd.DataFrame:
    """
    Copy of the dataframe with "correct" as True / False. Timeouts (correct = None)
    are shown as errors (see data_format_changes.py).
    """
    df = df.copy()
    df["correct"] = df["correct"].apply(dfc.correct_as_number) == 1
    return df


def number_of_correct_responses_plot(df_in: pd.DataFrame, ax: plt.Axes = None) -> plt.Axes:
    if ax is None:
        ax = plt.gca()
    column_checker(df_in, required_columns={"correct_side", "correct"})
    df_in = _correct_as_bool(df_in)
    if "stimulus_modality" not in df_in.columns or df_in["stimulus_modality"].nunique() == 1:
        # create a copy of the df
        df = df_in.copy()
    else:
        # create a copy of the df
        df = df_in.copy()
        # Create a new column combining 'correct_side' and 'stimulus_modality' with a line break for the x-axis
        df["column_name_to_substitute"] = df["stimulus_modality"] + "\n" + df["correct_side"]
        # drop correct_side and rename x
        df = df.drop(columns=["correct_side"])
        df = df.rename(columns={"column_name_to_substitute": "correct_side"})
    columns_to_plot = ["correct", "correct_side"]
    if "early_pokeout" in df.columns:
        columns_to_plot.append("early_pokeout")
        # trials where it could not be computed (e.g. habituation) count as successful holds
        df["early_pokeout"] = df["early_pokeout"].astype(object).where(df["early_pokeout"].notna(), False).astype(bool)
        # Prepare data for plotting
        grouped = df.groupby(columns_to_plot).size().unstack(fill_value=0)
        # Call the new function
        return partially_stacked_barplot(grouped, ax=ax)
    else:
        return correct_left_and_right_plot(df, ax=ax)


def correct_left_and_right_plot(df: pd.DataFrame, ax: plt.Axes = None) -> plt.Axes:
    if ax is None:
        ax = plt.gca()
    column_checker(df, required_columns={"correct_side", "correct"})
    df = _correct_as_bool(df)
    colors = {True: color("correct"), False: color("incorrect")}
    sns.countplot(data=df, x="correct_side", hue="correct", ax=ax, hue_order=[False, True], palette=colors)
    if shows("full"):
        for bars in ax.containers:
            ax.bar_label(bars, fontsize="x-small")
    ax.set_xlabel("Correct side")
    ax.set_ylabel("Number of trials")
    ax.set_ylim(top=ax.get_ylim()[1] * 1.1)
    ax.legend(["Error", "Correct"], bbox_to_anchor=(0.5, 1), loc="upper center", ncol=2, borderaxespad=0.0)
    ax.get_legend().get_frame().set_linewidth(0.0)
    ax.get_legend().set_frame_on(False)
    # change labels of the legend
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def partially_stacked_barplot(grouped: pd.DataFrame, ax: plt.Axes = None) -> plt.Axes:
    if ax is None:
        ax = plt.gca()

    colors = {True: color("correct"), False: color("incorrect")}

    # Plot bars (a side with no correct, or no incorrect, trials gets an empty bar)
    sides = grouped.index.get_level_values("correct_side").unique()
    for i, correct in enumerate([True, False]):
        if correct in grouped.index.get_level_values("correct"):
            base = grouped.xs(correct, level="correct")
        else:
            base = pd.DataFrame(0, index=sides, columns=grouped.columns)
        base = base.reindex(sides, fill_value=0)

        base.plot(
            kind="bar",
            stacked=True,
            color=[colors[correct] if not early else "none" for early in base.columns],
            edgecolor=colors[correct],
            ax=ax,
            position=i,
            width=0.4,
            legend=False,
        )

    # Customize plot
    ax.set_xlabel("Correct side")
    ax.set_ylabel("Number of trials")
    ax.set_xticks(range(len(grouped.index.get_level_values("correct_side").unique())))
    ax.set_xticklabels(grouped.index.get_level_values("correct_side").unique(), rotation=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Adjust xlim to ensure bars are centered properly
    ax.set_xlim(-0.5, len(grouped.index.get_level_values("correct_side").unique()) - 0.5)
    if shows("full"):
        # the number of trials of each bar (filled: held the center port; empty: early withdrawal)
        for container in ax.containers:
            labels = [f"{bar.get_height():.0f}" if bar.get_height() > 0 else "" for bar in container]
            ax.bar_label(container, labels=labels, label_type="center", fontsize="xx-small")

    # Add legend
    legend_elements = [
        Line2D([0], [0], marker="o", color=colors[True], markersize=10, label="Correct"),
        Line2D([0], [0], marker="o", color=colors[False], markersize=10, label="Incorrect"),
        Patch(facecolor=color("neutral"), edgecolor=color("neutral"), label="Successful center hold"),
    ]
    ax.legend(handles=legend_elements, bbox_to_anchor=(0.5, 1), loc="lower center", ncol=2, frameon=False)

    return ax


def repeat_or_alternate_performance_plot(df: pd.DataFrame, ax: plt.Axes = None, **kwargs) -> plt.Axes:
    if ax is None:
        ax = plt.gca()
    column_checker(
        df,
        required_columns={
            "repeat_or_alternate",
            "repeat_or_alternate_performance",
            "total_trial",
        },
    )
    if "session_changes" in kwargs and len(kwargs["session_changes"]) > 1:
        for sc in kwargs["session_changes"][1:]:
            tt = df.loc[sc]["total_trial"]
            ax.axvline(tt, linestyle="--", color=color("reference"))
    sns.lineplot(
        data=df,
        x="total_trial",
        y="repeat_or_alternate_performance",
        hue="repeat_or_alternate",
        hue_order=["repeat", "alternate"],
        palette={"repeat": color("repeat"), "alternate": color("alternate")},
        ax=ax,
    )
    ax.set_xlabel("Trial number")
    ax.set_ylabel("Performance")
    ax.axhline(50, linestyle="--", color=color("reference"))
    ax.spines[["top", "right"]].set_visible(False)
    # x axis always starts at 0
    # ax.set_xlim(left=0)
    if "ylim" in kwargs:
        ax.set_ylim(kwargs["ylim"])
    # put the legend at the top in one row
    ax.legend(bbox_to_anchor=(0.5, 1.05), loc="upper center", ncol=2, borderaxespad=0.0)
    # remove box
    ax.get_legend().get_frame().set_linewidth(0.0)
    ax.get_legend().set_frame_on(False)

    return ax


def side_correct_performance_plot(df: pd.DataFrame, ax: plt.Axes, trials_to_show: int = 50) -> plt.Axes:
    # used for real time plotting
    column_checker(df, required_columns={"trial", "correct_side", "correct"})
    ax.clear()
    # select only the last X trials
    df = _correct_as_bool(df.tail(trials_to_show))
    sns.scatterplot(
        data=df,
        x="trial",
        y="correct_side",
        hue="correct",
        ax=ax,
        palette={True: color("correct"), False: color("incorrect")},
    )
    # make sure the y axis ticks are ascending, inverting the y axis
    ax.invert_yaxis()
    # plot the mean of the last 10 trials
    ax.plot(pd.Series([int(x) for x in df.correct]).rolling(10).mean(), color=color("fit"))
    # add a horizontal line at 50%
    ax.axhline(0.5, linestyle="--", color=color("reference"))
    # make the x axis to be at least 100 trials
    ax.set_xlim(left=max(0, df.trial.min() - 1), right=max(trials_to_show, df.trial.max() + 1))

    return ax


def performance_by_decision_plot(df: pd.DataFrame, ax: plt.Axes = None, **kwargs) -> plt.Axes:
    if ax is None:
        ax = plt.gca()
    column_checker(df, required_columns={"correct", "correct_side_repeat_or_alternate", "trial_group"})
    sns.lineplot(
        data=df,
        x="trial_group",
        y="correct",
        hue="correct_side",
        palette={side: color(side) for side in ("left", "right")},
        style="repeat_or_alternate",
        errorbar=None,
        linewidth=1.2,
        ax=ax,
    )
    # rotate the x-axis labels and align them to the end
    # for label in ax.get_xticklabels():
    #     label.set_rotation(45)
    #     label.set_horizontalalignment('right')
    # ax.set_title('Performance by "decision"', pad=20)
    ax.set_xlabel("Trials")
    ax.set_ylabel("Performance")
    # Filter legend to only include entries with handles (skip titles like "correct_side")
    handles, labels = ax.get_legend_handles_labels()
    # clean handles and labels to only include the ones that are not titles
    for handle, label in zip(handles, labels):
        if label not in ["left", "right", "repeat", "alternate"]:
            handles.remove(handle)
            labels.remove(label)
    # Recreate legend with only handle-associated labels
    ax.legend(handles=handles, labels=labels, frameon=False, title="")

    # remove the top and right spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # start the x axis at min value
    try:
        ax.set_xlim(left=df["trial_group"].min())
    except Exception as e:
        print(f"Error setting x-axis limits: {e}")

    return ax
