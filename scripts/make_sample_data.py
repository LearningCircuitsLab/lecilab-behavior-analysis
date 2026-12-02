"""
Builds sample_data/: the trials, events and sessions summaries of a few
mice of one project, for the documentation, the gallery and the tutorial.

It keeps the folder structure of the data of the village
(<project>/sessions/<mouse>/<mouse>.csv.gz and <project>/<setup>/...), so
that the examples load it with the same functions as real data
(io.loading.load_project_trials and load_project_logs, with root=sample_data).

To keep it small (about 45 MB), it keeps the first months of training, and
the sound levels of the cloud of tones (auditory_stimulus) are rounded to
0.1 dB (three quarters of the size of the trials were those decimals).
The events leave out the tags detected and the states of the village.

Usage (from the repository, with the data of the project in the data folder):

    python scripts/make_sample_data.py [--source DATA_FOLDER]
"""

import argparse
import re
import shutil
from pathlib import Path

import pandas as pd

PROJECT = "COT_cannula_data"
MICE = ["NUO001", "NUO002", "NUO003", "NUO009"]
# habituation, visual, auditory (cloud of tones) and multisensory training
UNTIL = "2025-12-01"
OUT = Path(__file__).resolve().parents[1] / "sample_data"

DECIMALS = re.compile(r"(\d+\.\d)\d+")


def round_tones(text):
    """The sound levels of a cloud of tones with one decimal."""
    return DECIMALS.sub(r"\1", text) if isinstance(text, str) else text


def before_end(df: pd.DataFrame) -> pd.DataFrame:
    return df[pd.to_datetime(df["date"], errors="coerce") < pd.Timestamp(UNTIL)]


def read_events(folder: Path) -> pd.DataFrame:
    """events.csv and the files of old_events, as load_setup_logs reads them."""
    from lecilab_behavior_analysis.io.loading import read_csv_with_specific_number_of_columns

    files = sorted((folder / "old_events").glob("*.csv")) + [folder / "events.csv"]
    frames = [
        read_csv_with_specific_number_of_columns(str(f), expected_columns=4, sep=";") for f in files if f.exists()
    ]
    return pd.concat(frames, ignore_index=True).drop_duplicates() if frames else pd.DataFrame()


def main(source: Path) -> None:
    project = OUT / PROJECT
    shutil.rmtree(project, ignore_errors=True)
    for mouse in MICE:
        trials = before_end(
            pd.read_csv(source / PROJECT / "sessions" / mouse / f"{mouse}.csv", sep=";", low_memory=False)
        )
        if "auditory_stimulus" in trials.columns:
            trials["auditory_stimulus"] = trials["auditory_stimulus"].map(round_tones)
        folder = project / "sessions" / mouse
        folder.mkdir(parents=True)
        trials.to_csv(
            folder / f"{mouse}.csv.gz", sep=";", index=False, compression={"method": "gzip", "compresslevel": 9}
        )
        print(f"{mouse}: {len(trials)} trials")

    for setup in sorted(p for p in (source / PROJECT).iterdir() if p.is_dir() and p.name != "sessions"):
        folder = project / setup.name
        summary_path = setup / "sessions_summary.csv"
        if summary_path.exists():
            summary = before_end(pd.read_csv(summary_path, sep=";"))
            summary = summary[summary["subject"].isin(MICE)]
            if len(summary):
                folder.mkdir(parents=True, exist_ok=True)
                summary.to_csv(folder / "sessions_summary.csv", sep=";", index=False)
        events = read_events(setup)
        if len(events) and folder.exists():
            events = before_end(events)
            # the events of these mice, and those of the setup (subject "system")
            events = events[events["subject"].isin(MICE + ["system"])]
            # without what no analysis reads (tags of every mouse, the states of the village)
            internal = events["description"].str.match(r"Tag detected|Going to \w+ State|Sync completed", na=False)
            events = events[~internal]
            events.sort_values("date", kind="stable").to_csv(folder / "events.csv", sep=";", index=False)

    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    print(f"{OUT}: {size / 1e6:.1f} MB")


if __name__ == "__main__":
    from lecilab_behavior_analysis.io.server import get_outpath

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=get_outpath(), help="the data folder (default: the one of this computer)")
    main(Path(parser.parse_args().source))
