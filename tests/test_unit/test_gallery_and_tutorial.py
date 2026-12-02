"""The examples of the gallery (docs/source/gallery_examples.py) and the tutorial notebook draw without errors."""

import os
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pytest
from matplotlib import pyplot as plt

REPO = Path(__file__).parents[2]
sys.path.insert(0, str(REPO / "docs" / "source"))

import gallery_examples  # noqa: E402


@pytest.fixture(scope="module")
def summary():
    return pd.read_csv(REPO / "tests" / "data" / "NUO003_sessions_summary.csv", sep=";")


@pytest.fixture(scope="module")
def cohort(prepared_trials):
    """Two mice: the excerpt, and a copy of it with another name."""
    other = prepared_trials.copy()
    other["subject"] = "NUO004"
    return pd.concat([prepared_trials, other], ignore_index=True)


@pytest.mark.parametrize("item", gallery_examples.EXAMPLES, ids=lambda item: item.function.__name__)
def test_gallery_example(item, prepared_trials, summary, cohort):
    day = prepared_trials[prepared_trials["year_month_day"] == "2025-10-15"]  # a day of the excerpt
    inputs = {"trials": prepared_trials, "day": day, "summary": summary, "events": None, "cohort": cohort}
    fig = gallery_examples.run(item, **inputs)
    if item.interactive:
        assert fig.to_html(include_plotlyjs=False)
    else:
        assert fig.axes
        plt.close(fig)


def test_gallery_code_is_shown():
    """The page shows the body of each example (make_examples.example_code)."""
    import make_examples

    code = make_examples.example_code(gallery_examples.training_matrix_example)
    assert code.startswith("from matplotlib import pyplot as plt")
    assert "training_matrix_plot(p_left, sessions, settings" in code
    assert "return" not in code.splitlines()[-1]
    assert make_examples.example_code(gallery_examples.cohort_example).splitlines()[-1].startswith("fig = ")


def test_tutorial_notebook_runs(tmp_path):
    pytest.importorskip("marimo")
    result = subprocess.run(
        [sys.executable, str(REPO / "notebooks" / "tutorial.py")],
        cwd=tmp_path,  # from another folder: the notebook finds the data next to itself
        env={**os.environ, "MPLBACKEND": "Agg"},
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    assert "lapses:" in result.stdout


def test_sample_data_is_a_project_folder():
    """sample_data (scripts/make_sample_data.py) is read as the data of the village."""
    import make_examples

    from lecilab_behavior_analysis.io.loading import find_setups, load_session_dates

    assert find_setups(make_examples.PROJECT, make_examples.SAMPLE_DATA) == ["village02"]
    dates = load_session_dates(make_examples.PROJECT, make_examples.MICE, root=make_examples.SAMPLE_DATA)
    assert sorted(dates["subject"].unique()) == make_examples.MICE
