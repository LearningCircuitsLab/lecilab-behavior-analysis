"""Searching the sessions of the cluster (io.sessions), on a small copy of its folders."""

import json
import logging
import subprocess
import sys

import pandas as pd
import pytest

from lecilab_behavior_analysis.io import server
from lecilab_behavior_analysis.io import sessions as se


def _summary(path, rows):
    """rows: (date, subject, stage, note)"""
    path.parent.mkdir(parents=True, exist_ok=True)
    settings = [json.dumps({"current_training_stage": stage, "observations": note}) for *_, stage, note in rows]
    pd.DataFrame(
        {
            "date": [r[0] for r in rows],
            "subject": [r[1] for r in rows],
            "task": "TwoAFC",
            "trials": 100,
            "settings": settings,
        }
    ).to_csv(path, sep=";", index=False)


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    """Two folders like those of the cluster; the commands run on this computer instead of through ssh."""
    if sys.platform == "darwin":
        pytest.skip("the commands are for the cluster, which is Linux: find of macOS has no -printf")
    storage, archive = tmp_path / "storage", tmp_path / "archive"
    files = {
        storage: [
            "new_data/sessions/M1/M1_TwoAFC_20260801_100000.csv",
            "new_data/sessions/M1/M1_TwoAFC_20260701_100000.csv",
            "new_data/sessions/M1/M1_TwoAFC_20260701_100000_RAW.csv",
            "new_data/sessions/M1/M1.csv",
            "new_data/sessions/M_2/M_2_Two_AFC_20260802_100000.csv",
        ],
        archive: [
            "new_data/sessions/M1/M1_TwoAFC_20260701_100000.csv",  # also in storage
            "old_data/sessions/M3/M3_TwoAFC_20250101_100000.csv",
        ],
    }
    for folder, names in files.items():
        for name in names:
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_text("x" * 1000)
    july, august = "2026-07-01 10:00:00", "2026-08-01 10:00:00"
    _summary(
        storage / "new_data/box1/sessions_summary.csv", [(july, "M1", "easy", ""), (august, "M1", "hard", "saline")]
    )
    _summary(archive / "old_data/sessions_summary.csv", [("2025-01-01 10:00:00", "M3", "easy", "")])
    _summary(archive / "other_data/box1/sessions_summary.csv", [(july, "M1", "easy", "")])  # repeated
    _summary(archive / "_superseded/old_data/sessions_summary.csv", [("2024-01-01 10:00:00", "M9", "easy", "")])
    monkeypatch.setattr(server.socket, "gethostname", lambda: "minibaps2")
    return [str(storage), str(archive)]


def test_list_cluster_sessions(cluster):
    sessions = se.list_cluster_sessions(cluster)
    assert list(sessions.columns) == se.SESSION_LIST_COLUMNS
    # only session files, each session once, sorted by date
    assert sessions["subject"].tolist() == ["M3", "M1", "M1", "M_2"]
    assert sessions["task"].tolist() == ["TwoAFC", "TwoAFC", "TwoAFC", "Two_AFC"]
    assert sessions["date"].iloc[0] == pd.Timestamp("2025-01-01 10:00:00")
    assert sessions.loc[sessions["subject"] == "M1", "folder"].unique().tolist() == [cluster[0]]
    assert sessions["megabytes"].iloc[0] == 0.001


def test_a_folder_without_access_is_skipped(cluster, caplog):
    with caplog.at_level(logging.WARNING):
        sessions = se.list_cluster_sessions(["/not a folder", cluster[1]])
        summaries = se.load_sessions_summaries(["/not a folder"], root="/also not a folder")
    assert len(sessions) == 2 and summaries.empty
    assert caplog.text.count("/not a folder") >= 2
    assert se.list_cluster_sessions(["/not a folder"]).empty
    assert se.subjects_overview(summaries).empty


def test_load_sessions_summaries(cluster, tmp_path):
    summaries = se.load_sessions_summaries(cluster, root=tmp_path / "nothing")
    assert summaries["subject"].tolist() == ["M3", "M1", "M1"]  # once each, without the _superseded folder
    assert summaries["setup"].tolist() == ["", "box1", "box1"]
    only_here = se.load_sessions_summaries(root=cluster[1], cluster=False)
    assert only_here["subject"].tolist() == ["M3", "M1"]


def test_subjects_overview(cluster, tmp_path):
    summaries = se.load_sessions_summaries(cluster, root=tmp_path / "nothing")
    overview = se.subjects_overview(summaries).set_index("subject")
    assert overview.loc["M1", "stages"] == "easy, hard"
    assert overview.loc["M1", ["sessions", "trials", "notes"]].tolist() == [2, 200, 1]
    # with the sessions: the project, and the subjects that are in no summary
    sessions = se.list_cluster_sessions(cluster)
    overview = se.subjects_overview(summaries, sessions, since="2026-07-25")
    assert overview["subject"].tolist() == ["M_2", "M1"]
    assert overview["project"].tolist() == ["new_data", "new_data"]
    assert overview["stages"].tolist() == ["", "hard"] and overview["trials"].tolist() == [0, 100]
    assert se.subjects_overview(summaries, sessions, until="2026-01-01")["subject"].tolist() == ["M3"]


def test_run_on_cluster_uses_ssh_from_other_computers(monkeypatch):
    calls = []

    def fake_run(arguments, **kwargs):
        calls.append(arguments)
        return subprocess.CompletedProcess(arguments, 255, b"", b"Permission denied\n")

    monkeypatch.setattr(server, "get_idibaps_cluster_credentials", lambda: {"username": "u", "host": "h"})
    monkeypatch.setattr(server.subprocess, "run", fake_run)
    assert server.run_on_cluster("ls") == (b"", "Permission denied")
    assert calls[0][0] == "ssh" and calls[0][-2:] == ["u@h", "ls"]


def test_download_subjects(monkeypatch, tmp_path, capsys):
    calls = []

    def fake_run(arguments, input, **kwargs):
        calls.append((arguments, input))
        return subprocess.CompletedProcess(arguments, 23 if "bad" in input else 0, "", "no such file")

    monkeypatch.setattr(server, "get_idibaps_cluster_credentials", lambda: {"username": "u", "host": "h"})
    monkeypatch.setattr(server.subprocess, "run", fake_run)
    assert server.download_subjects({"p": ["M1", "M2"]}, root=tmp_path)
    arguments, files = calls[0]
    assert files.splitlines() == ["p/sessions/M1/M1.csv", "p/sessions/M2/M2.csv"]
    assert arguments[-2:] == ["u@h:/storage/training_village/", f"{tmp_path}/"]
    assert not server.download_subjects({"p": ["bad"]}, root=tmp_path)
    assert "no such file" in capsys.readouterr().out


def test_a_failed_rsync_returns_false(monkeypatch, tmp_path):
    failed = subprocess.CompletedProcess("rsync", 23)
    monkeypatch.setattr(server.subprocess, "run", lambda *args, **kwargs: failed)
    login = {"username": "u", "host": "h"}
    assert server.rsync_cluster_data("p", "file", login, str(tmp_path)) is False
    assert server.rsync_specific_file("file", login, str(tmp_path)) is False
