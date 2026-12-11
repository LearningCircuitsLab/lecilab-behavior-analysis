"""
Which subjects trained, when, and on what: searching the sessions of the
cluster without downloading the trials.

The village saves two light things about each session, next to its trials:

- the **name of its file**,
  <project>/sessions/<subject>/<subject>_<task>_<YYYYMMDD_HHMMSS>.csv, which
  tells who trained and when. Listing the names of a whole data folder takes a
  few seconds (list_cluster_sessions).
- a line in the **sessions_summary.csv** of its setup (box), with its trials,
  water, weight and all its settings, including the training stage and the
  notes written by hand, e.g. injections (load_sessions_summaries).

Both have the start of the session, so they are matched by subject and date.

Functions:

- list_cluster_sessions: one row per session saved in the cluster.
- load_sessions_summaries: the summaries of every project and setup, together.
- subjects_overview: one row per subject, with its dates, stages and notes.

To read the settings of a session see io.settings; to copy the trials of the
chosen subjects, io.server.download_subjects.
"""

import io
import logging
import re
import shlex
import tarfile
from pathlib import Path
from typing import Any, List, Optional, Sequence, Union

import pandas as pd

from lecilab_behavior_analysis.io.server import CLUSTER_FOLDERS, get_outpath, run_on_cluster
from lecilab_behavior_analysis.io.settings import session_settings_table

logger = logging.getLogger(__name__)

# <project>/sessions/<subject>/<subject>_<task>_<YYYYMMDD_HHMMSS>.csv
SESSION_FILE = re.compile(
    r"^(?P<project>[^/]+)/sessions/(?P<subject>[^/]+)/(?P=subject)_(?P<task>.+)_(?P<date>\d{8}_\d{6})\.csv$"
)
SESSION_LIST_COLUMNS = ["project", "subject", "task", "date", "megabytes", "folder"]
SUMMARY = "sessions_summary.csv"


def list_cluster_sessions(folders: Sequence[str] = CLUSTER_FOLDERS) -> pd.DataFrame:
    """
    One row per session saved in the cluster, from the names of the files
    (nothing is downloaded): project, subject, task, date (its start),
    megabytes (of its trials) and folder, sorted by date.

    A folder that cannot be read is skipped with a warning. A session that is in
    several folders (e.g. also archived) appears once, in the first of them.
    """
    rows = []
    for folder in folders:
        # %P: path inside the folder; %s: bytes
        output, error = run_on_cluster(
            f"find {shlex.quote(folder)} -mindepth 4 -maxdepth 4 -path '*/sessions/*' -name '*.csv'"
            " -printf '%P\\t%s\\n'"
        )
        if not output:
            logger.warning("No sessions read from %s: %s", folder, error or "it has none")
        for line in output.decode("utf-8").splitlines():
            path, _, size = line.rpartition("\t")
            session = SESSION_FILE.match(path)  # other files (<subject>.csv, *_RAW.csv...) do not match
            if session:
                rows.append({**session.groupdict(), "megabytes": int(size) / 1e6, "folder": folder})
    sessions = pd.DataFrame(rows, columns=SESSION_LIST_COLUMNS)
    sessions["date"] = pd.to_datetime(sessions["date"], format="%Y%m%d_%H%M%S")
    sessions = sessions.drop_duplicates(["project", "subject", "task", "date"])
    return sessions.sort_values("date", kind="stable").reset_index(drop=True)


def _read_summary(file: Any, path: str) -> Optional[pd.DataFrame]:
    """One sessions_summary.csv, or None (with a warning) if it cannot be read."""
    try:
        summary = pd.read_csv(file, sep=";")
        summary["date"] = pd.to_datetime(summary["date"], errors="coerce")
        summary["subject"] = summary["subject"].astype(str)
    except Exception as error:
        logger.warning("Could not read %s: %s: %s", path, type(error).__name__, error)
        return None
    folders = Path(path).parts[:-1]  # <project>/<setup>, or <project> in old projects
    summary["setup"] = folders[1] if len(folders) > 1 else ""
    return summary


def load_sessions_summaries(
    folders: Sequence[str] = CLUSTER_FOLDERS,
    root: Optional[Union[str, Path]] = None,
    cluster: bool = True,
) -> pd.DataFrame:
    """
    The sessions summaries of every project and setup in one table, one row per
    session, sorted by date: date (its start), subject, task, trials, water,
    weight, setup, settings (as text, see io.settings)...

    They are read from the cluster (about 1 MB in total, nothing is saved) and
    from the data folder of this computer. The summary of a box has the sessions
    of every subject that used it, whatever their project, so the same session
    can be in several files: it is kept once.

    Args:
        folders: folders of the cluster with the projects.
        root: data folder of this computer (get_outpath() by default).
        cluster: False to read only this computer.
    """
    summaries: List[Optional[pd.DataFrame]] = []
    for folder in folders if cluster else ():
        output, error = run_on_cluster(
            f"cd {shlex.quote(folder)} && find . -mindepth 2 -maxdepth 3 -name {SUMMARY} -not -path './_*' -print0"
            " | tar cz --null -T -"
        )
        if not output:
            logger.warning("No summaries read from %s: %s", folder, error or "it has none")
            continue
        with tarfile.open(fileobj=io.BytesIO(output)) as files:
            summaries += [_read_summary(files.extractfile(f), f.name) for f in files if f.isfile()]
    root = Path(root) if root is not None else Path(get_outpath())
    for pattern in (f"*/{SUMMARY}", f"*/*/{SUMMARY}"):
        paths = [path.relative_to(root) for path in sorted(root.glob(pattern))]
        summaries += [_read_summary(root / path, str(path)) for path in paths if not str(path).startswith("_")]
    # columns that are empty in a file do not decide the type of the others
    tables = [s.dropna(axis="columns", how="all") for s in summaries if s is not None and not s.empty]
    if not tables:
        return pd.DataFrame(columns=["date", "subject", "task", "setup", "settings"])
    together = pd.concat(tables, ignore_index=True).dropna(subset=["date"])
    together = together.drop_duplicates(["subject", "date", "task"])
    return together.sort_values("date", kind="stable").reset_index(drop=True)


def _in_order(values: pd.Series) -> str:
    """The different values, in the order they appeared."""
    values = values.dropna().astype(str).str.strip()
    return ", ".join(dict.fromkeys(values[values != ""]))


def subjects_overview(
    summaries: pd.DataFrame,
    sessions: Optional[pd.DataFrame] = None,
    since: Optional[Any] = None,
    until: Optional[Any] = None,
) -> pd.DataFrame:
    """
    What each subject did: one row per subject (and project, if sessions are
    given), the most recently trained first, with

    - first, last: its first and last session,
    - sessions: how many, and trials: their trials,
    - setups: the boxes it used,
    - stages: the training stages, in the order it went through them,
    - notes: how many sessions have a note written by hand (observations),
    - megabytes: size of its trials (if sessions are given).

    Args:
        summaries: from load_sessions_summaries.
        sessions: from list_cluster_sessions. It adds the project, and the
            sessions that are in no summary.
        since, until: only sessions that started from since, and before until.
    """
    settings = session_settings_table(summaries)
    settings = settings.reindex(columns=["subject", "date", "task", "current_training_stage", "observations"])
    details = ["subject", "date", "task", "setup", "trials"]
    table = summaries.reindex(columns=details).merge(
        settings.drop_duplicates(["subject", "date", "task"]), on=["subject", "date", "task"], how="left"
    )
    keys = ["subject"]
    if sessions is not None:
        keys = ["project", "subject"]
        table = sessions.merge(table, on=["subject", "date", "task"], how="left")
    if since is not None:
        table = table[table["date"] >= pd.Timestamp(since)]
    if until is not None:
        table = table[table["date"] < pd.Timestamp(until)]
    table = table.assign(
        has_note=table["observations"].fillna("").astype(str).str.strip() != "",
        trials=pd.to_numeric(table["trials"], errors="coerce"),
    ).sort_values("date", kind="stable")
    columns = {
        "first": ("date", "min"),
        "last": ("date", "max"),
        "sessions": ("date", "size"),
        "trials": ("trials", "sum"),
        "setups": ("setup", _in_order),
        "stages": ("current_training_stage", _in_order),
        "notes": ("has_note", "sum"),
    }
    if sessions is not None:
        columns["megabytes"] = ("megabytes", "sum")
    if table.empty:
        return pd.DataFrame(columns=keys + list(columns))
    overview = table.groupby(keys, as_index=False).agg(**columns)
    overview["trials"] = overview["trials"].astype(int)
    return overview.sort_values("last", ascending=False, kind="stable").reset_index(drop=True)
