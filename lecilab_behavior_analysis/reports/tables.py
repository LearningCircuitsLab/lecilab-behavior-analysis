"""Tables for the daily report."""

import numpy as np
import pandas as pd

from lecilab_behavior_analysis.reports.flags import MIN_DAYS_FOR_USUAL


def generate_tv_report(events: pd.DataFrame, sessions_summary: pd.DataFrame, hours: int = 24):
    """
    Detections, sessions, trials, water and weight of each subject in the last
    hours, and the last date of the data. The weight is the median of the
    sessions, because the scale sometimes gives a very wrong value.
    """
    events["date"] = pd.to_datetime(events["date"])
    sessions_summary["date"] = pd.to_datetime(sessions_summary["date"])

    # get the highest date in the events and sessions_summary dataframes
    max_date = max(events["date"].max(), sessions_summary["date"].max())
    time_hours_ago = pd.Timestamp(max_date) - pd.Timedelta(hours=hours)

    detections = events[
        (
            events["description"].str.startswith(("Subject not", "Detection in", "Large", "Multiple"))
            | (events["type"] == "START")
        )
        & (events["date"] >= time_hours_ago)
    ]
    sessions = events[(events["type"] == "START") & (events["date"] >= time_hours_ago)]
    before = sessions_summary[
        (sessions_summary["date"] < time_hours_ago)
        & (sessions_summary["date"] >= time_hours_ago - pd.Timedelta(days=7))
    ]
    sessions_summary = sessions_summary[sessions_summary["date"] >= time_hours_ago]

    subject_detections = detections.groupby("subject").size().to_dict()
    subject_sessions = sessions.groupby("subject").size().to_dict()
    subject_water = sessions_summary.groupby("subject")["water"].sum().to_dict()
    subject_trials = sessions_summary.groupby("subject")["trials"].sum().to_dict()
    subject_weight = sessions_summary.groupby("subject")["weight"].median().to_dict()
    # reduce the weight to two decimal places
    subject_weight = {k: round(v, 2) if not np.isnan(v) else np.nan for k, v in subject_weight.items()}

    # the mice that were detected, and those that worked in the previous 7
    # days: a mouse that nobody saw today must not disappear from the table
    recent = before["subject"].unique()
    # (the messages of the village itself have the subject "system")
    subjects = sorted((set(subject_detections) | set(recent)) - {"system"})

    report_df = pd.DataFrame(
        {
            "Subject": subjects,
            "Detections": [subject_detections.get(subj, 0) for subj in subjects],
            "Sessions": [subject_sessions.get(subj, 0) for subj in subjects],
            "Trials": [subject_trials.get(subj, 0) for subj in subjects],
            "Water Consumed (μl)": [round(subject_water.get(subj, 0)) for subj in subjects],
            "Weight (g)": [subject_weight.get(subj, np.nan) for subj in subjects],
        }
    )

    return report_df, max_date


def usual_values(sessions_summary: pd.DataFrame, until: pd.Timestamp, hours: int = 24) -> pd.DataFrame:
    """
    What is normal for each mouse: its trials in a period of this many hours
    and its weight, as medians of the 7 days before "until". A row per
    subject; NaN for mice with little data (see flags.MIN_DAYS_FOR_USUAL).
    """
    dates = pd.to_datetime(sessions_summary["date"])
    before = sessions_summary[(dates < until) & (dates >= until - pd.Timedelta(days=7))]
    # number the periods backwards from "until"
    period = ((until - pd.to_datetime(before["date"])) / pd.Timedelta(hours=hours)).astype(int)
    trials = before.groupby(["subject", period.rename("period")])["trials"].sum().groupby("subject")
    enough = trials.size() >= MIN_DAYS_FOR_USUAL
    usual = pd.DataFrame({"trials": trials.median(), "weight": before.groupby("subject")["weight"].median()})
    return usual.where(enough)
