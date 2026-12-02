"""Styles of the plots (style.py): detail levels, palettes, fixed colours of stages and modalities."""

import matplotlib

matplotlib.use("Agg")

import matplotlib as mpl
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from matplotlib.colors import to_hex, to_rgb

from lecilab_behavior_analysis import style
from lecilab_behavior_analysis.figure_styles import figure_style_guido
from lecilab_behavior_analysis.figures import session_summary, subject_progress
from lecilab_behavior_analysis.plots import psychometric_plot, win_stay_lose_switch_plot


@pytest.fixture(autouse=True)
def back_to_the_default():
    """Each test starts and ends with the report style and the matplotlib defaults."""
    with mpl.rc_context():
        style.set_style("report")
        yield
        style.set_style("report")


def brightness(colour) -> float:
    return sum(to_rgb(colour))


def test_the_default_is_the_report_style():
    assert style.current_style().name == "report"
    assert style.current_style().detail == "standard"
    assert style.color("correct") == "forestgreen"
    assert style.shows("standard") and not style.shows("full")


def test_set_and_use_style():
    style.set_style("publication")
    assert style.current_style().palette.name == "colorblind"
    assert mpl.rcParams["pdf.fonttype"] == 42 and mpl.rcParams["font.size"] == 7
    with style.use_style("full", palette="grayscale") as inside:
        assert style.current_style() is inside and style.shows("full")
        assert style.color("correct") == "0.15"
    assert style.current_style().name == "publication"  # back after the block
    assert not style.shows("standard")


def test_change_some_colours():
    custom = style.get_style("report", colors={"correct": "green", "visual": "purple", "Manual_training": "black"})
    with style.use_style(custom):
        assert style.color("correct") == "green"
        assert style.modality_color("visual") == "purple"
        assert style.stage_color("Manual_training") == "black"
        assert style.color("incorrect") == "firebrick"  # the others stay


def test_unknown_names_say_what_exists():
    with pytest.raises(ValueError, match="publication"):
        style.get_style("paper")
    with pytest.raises(ValueError, match="colorblind"):
        style.get_style(palette="pastel")
    with pytest.raises(KeyError, match="correct"):
        style.color("nothing")


def test_stages_have_the_colour_of_their_modality():
    visual = style.modality_color("visual")
    easy, hard = style.stage_color("TwoAFC_visual_easy"), style.stage_color("TwoAFC_visual_hard")
    assert brightness(easy) > brightness(visual) > brightness(hard)
    assert style.stage_color("TwoAFC_auditory-cot_easy") != easy
    assert style.stage_color("Habituation") == style.color("habituation")
    assert style.stage_color("Manual_training") == style.color("manual_training")
    assert style.stage_color("Some_new_stage") is None
    colours = style.stage_colors(["TwoAFC_visual_easy", "Some_new_stage", "Other_stage"])
    assert len(set(colours.values())) == 3  # the new stages get group colours


def test_many_groups_use_the_sequential_colormap():
    assert style.group_colors(3) == list(style.current_style().palette.groups[:3])
    many = style.group_colors(30)
    assert len(many) == 30 and many[0] == to_hex(plt.get_cmap("viridis")(0.0))


def test_publication_figures_have_no_titles(prepared_trials):
    fig, problems = subject_progress(prepared_trials, perf_window=100, style="publication")
    assert problems == []
    assert all(ax.get_title() == "" for ax in fig.axes)
    plt.close(fig)
    fig, _ = subject_progress(prepared_trials, perf_window=100)
    assert any(ax.get_title() for ax in fig.axes)
    plt.close(fig)


def test_full_shows_the_numbers(prepared_trials):
    df = pd.DataFrame({"x": [-4, -4, -2, -2, 2, 2, 4, 4] * 5, "y": [0, 0, 0, 1, 1, 0, 1, 1] * 5})
    counts = {}
    for name in ("report", "full"):
        with style.use_style(name):
            fig, ax = plt.subplots()
            psychometric_plot(df, x="x", y="y", ax=ax, valueType="discrete")
            counts[name] = len(ax.texts)
            plt.close(fig)
    assert counts["report"] == 0 and counts["full"] == 4 + 1  # a number per point, and the fit
    points = pd.DataFrame({"session": [1, 2], "win_stay": [0.6, 0.7], "lose_switch": [0.4, 0.5], "n_trials": [80, 120]})
    with style.use_style("full"):
        fig, ax = plt.subplots()
        win_stay_lose_switch_plot(points, hue="session", ax=ax)
        assert {"80", "120"} <= {t.get_text() for t in ax.texts}
        plt.close(fig)


def test_every_style_draws_every_panel(prepared_trials):
    day = prepared_trials[prepared_trials["year_month_day"] == "2025-10-15"]
    for name in style.STYLES:
        for palette in style.PALETTES:
            fig, problems = session_summary(day, style=style.get_style(name, palette=palette))
            assert problems == [], (name, palette, problems)
            plt.close(fig)
    assert style.current_style().name == "report"  # a figure's style does not stay


def test_the_old_guido_style_is_the_publication_style():
    colours = figure_style_guido(font_size=8)
    assert style.current_style().name == "publication"
    assert mpl.rcParams["font.size"] == 8
    assert colours == {"hit": style.color("correct"), "miss": style.color("incorrect")}
