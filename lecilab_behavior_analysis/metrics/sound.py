"""Statistics of the cloud-of-tones stimulus."""

import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


def get_sound_stats(sound_dict: dict) -> dict:
    """
    This method returns a dictionary with the actual sound statistics
    of two sound matrices like a cloud of tones

    Args:
        sound_dict (dict): Dictionary with the entries for the two sound matrices

    Returns:
        sound_stats (dict): Dictionary with the sound statistics
    """
    # if the entries are dictionaries, convert them to dataframes
    if isinstance(sound_dict["high_tones"], dict):
        high_mat = pd.DataFrame(sound_dict["high_tones"])
    else:
        high_mat = sound_dict["high_tones"]
    if isinstance(sound_dict["low_tones"], dict):
        low_mat = pd.DataFrame(sound_dict["low_tones"])
    else:
        low_mat = sound_dict["low_tones"]
    # make the matrices binary
    high_mat = (high_mat > 0).astype(int)
    low_mat = (low_mat > 0).astype(int)
    # get the sound statistics
    high_mat_stats = analyze_sound_matrix(high_mat)
    low_mat_stats = analyze_sound_matrix(low_mat)
    # calculate the evidence strength for the high sound
    total_high_evidence_strength = sound_evidence_strength(
        high_mat_stats["percentage_of_timebins_with_evidence"], low_mat_stats["percentage_of_timebins_with_evidence"]
    )

    sound_stats = {
        "high_tones": high_mat_stats,
        "low_tones": low_mat_stats,
        "total_evidence_strength": total_high_evidence_strength,
    }

    return sound_stats


def analyze_sound_matrix(matrix: pd.DataFrame) -> dict:
    """
    This method analyzes a sound matrix and returns a dictionary with the sound statistics

    Args:
        matrix (pd.DataFrame): Sound matrix to analyze

    Returns:
        sound_stats (dict): Dictionary with the matrix statistics
    """
    # calculate the number of 1s
    evidences = np.sum(matrix.values)
    # calculate the percentage of 1s
    perc = evidences / matrix.size
    # calculate the real probability
    # of having at least one 1 in each column
    colsums = matrix.sum(axis=0)
    real_prob = np.sum(colsums > 0) / len(colsums)

    return {
        "number_of_tones": evidences,
        "total_percentage_of_tones": perc,
        "percentage_of_timebins_with_evidence": real_prob,
    }


def sound_evidence_strength(x, y):
    return (x - y) / (x + y)


def get_decibels_of_cloud_of_tones(sound_dict: dict) -> dict:
    # if the entries are dictionaries, convert them to dataframes
    if isinstance(sound_dict["high_tones"], dict):
        high_mat = pd.DataFrame(sound_dict["high_tones"])
    else:
        high_mat = sound_dict["high_tones"]
    if isinstance(sound_dict["low_tones"], dict):
        low_mat = pd.DataFrame(sound_dict["low_tones"])
    else:
        low_mat = sound_dict["low_tones"]
    # get the mean of the values that are different than zero
    high_db = high_mat[high_mat > 0].mean(axis=None)
    low_db = low_mat[low_mat > 0].mean(axis=None)
    # concatenate both dataframes
    combined_db = pd.concat([high_mat, low_mat], axis=1)
    overall_db = combined_db[combined_db > 0].mean(axis=None)

    return {"high_db": high_db, "low_db": low_db, "overall_db": overall_db}


def get_timebin_evidence(trial):
    evidence_timebin = np.zeros(len(trial["high_tones"]))
    for t, n in zip(trial["high_tones"], range(len(trial["high_tones"]))):
        for freq in trial["high_tones"][t]:
            if trial["high_tones"][t][freq] > 0:
                evidence_timebin[n] += 1
        for freq in trial["low_tones"][t]:
            if trial["low_tones"][t][freq] > 0:
                evidence_timebin[n] -= 1
    return evidence_timebin


def add_auditory_real_statistics(df: pd.DataFrame) -> pd.DataFrame:
    df["number_of_tones_high"] = df["auditory_real_statistics"].apply(
        lambda x: eval(x)["high_tones"]["number_of_tones"]
    )
    df["number_of_tones_low"] = df["auditory_real_statistics"].apply(lambda x: eval(x)["low_tones"]["number_of_tones"])
    df["total_percentage_of_tones_high"] = df["auditory_real_statistics"].apply(
        lambda x: eval(x)["high_tones"]["total_percentage_of_tones"]
    )
    df["total_percentage_of_tones_low"] = df["auditory_real_statistics"].apply(
        lambda x: eval(x)["low_tones"]["total_percentage_of_tones"]
    )
    df["percentage_of_timebins_with_evidence_high"] = df["auditory_real_statistics"].apply(
        lambda x: eval(x)["high_tones"]["percentage_of_timebins_with_evidence"]
    )
    df["percentage_of_timebins_with_evidence_low"] = df["auditory_real_statistics"].apply(
        lambda x: eval(x)["low_tones"]["percentage_of_timebins_with_evidence"]
    )
    # df['total_evidence_strength'] = df['auditory_real_statistics'].apply(lambda x: eval(x)['total_evidence_strength'])
    # the total evidence strength needs to be recalculated as in the task it was done with
    # suboptimal values (number of tones instead of percentage of timebins with evidence)
    df["total_evidence_strength"] = df.apply(
        lambda row: sound_evidence_strength(
            row["percentage_of_timebins_with_evidence_high"], row["percentage_of_timebins_with_evidence_low"]
        ),
        axis=1,
    )
    return df


# a value of a saved cloud of tones: "5000.0: 63.1" (the frequencies and the time bins are followed by ":")
_TONE_LEVEL = re.compile(r": ?(nan|[-+]?[\d.]+(?:[eE][-+]?\d+)?)")


def _names_of_first_bins(stimulus: str) -> str:
    """The frequencies of the first time bin of the high and of the low tones, as text."""
    first_bins = [stimulus.split(name, 1)[-1].split("}", 1)[0] for name in ("high_tones", "low_tones")]
    return " ".join(part.split(":")[0] for first in first_bins for part in first.split("{")[-1].split(","))


def cloud_of_tones_levels(stimuli: Iterable[Any]) -> Tuple[np.ndarray, np.ndarray]:
    """
    The cloud of tones of many trials as one array, to study which tones drive
    the choices (e.g. temporal kernels).

    Args:
        stimuli: the auditory_stimulus column of the trials (text, as saved, or
            dictionaries). Other trials (visual, white noise, empty) are allowed.

    Returns (levels, frequencies):

    - levels: trials x frequencies x time bins, float32. Loudness in dB of each
      tone, 0 where there was none. NaN in the time bins that a shorter sound
      did not have, and in the trials without a cloud of tones.
    - frequencies: of each row, in Hz, from low to high.

    Every sound must have the same frequencies (the number of time bins can
    change). Reading the numbers directly is several times faster than
    evaluating the text; the layout is checked once for each kind of sound.
    """
    stimuli = list(stimuli)
    frequencies: Optional[np.ndarray] = None
    layouts: Dict[Tuple[int, str], Tuple[int, int]] = {}  # (values, first time bin) -> low and high frequencies
    values: List[Optional[np.ndarray]] = []
    for stimulus in stimuli:
        if isinstance(stimulus, dict):
            stimulus = str(stimulus)
        if not isinstance(stimulus, str) or "high_tones" not in stimulus:
            values.append(None)
            continue
        numbers = np.array(_TONE_LEVEL.findall(stimulus), dtype=np.float32)
        layout = (len(numbers), _names_of_first_bins(stimulus))
        if layout not in layouts:
            tones = eval(stimulus, {"nan": np.nan})
            high, low = (list(next(iter(tones[name].values()))) for name in ("high_tones", "low_tones"))
            if list(tones) != ["high_tones", "low_tones"] or low + high != sorted(low + high):
                raise ValueError("The cloud of tones is not saved as high_tones, low_tones, from low to high frequency")
            if frequencies is None:
                frequencies = np.array(low + high, dtype=float)
            elif list(frequencies) != low + high:
                raise ValueError("The trials have clouds of tones with different frequencies")
            layouts[layout] = (len(low), len(high))
        n_low, n_high = layouts[layout]
        bins = len(numbers) // (n_low + n_high)
        # saved by time bin, the high tones first
        high_tones = numbers[: bins * n_high].reshape(bins, n_high)
        low_tones = numbers[bins * n_high :].reshape(bins, n_low)
        values.append(np.hstack([low_tones, high_tones]).T)
    if frequencies is None:
        return np.full((len(stimuli), 0, 0), np.nan, dtype=np.float32), np.array([])
    longest = max(v.shape[1] for v in values if v is not None)
    levels = np.full((len(stimuli), len(frequencies), longest), np.nan, dtype=np.float32)
    for trial, value in enumerate(values):
        if value is not None:
            levels[trial, :, : value.shape[1]] = value
    return levels, frequencies


def tones_evidence(levels: np.ndarray) -> np.ndarray:
    """
    Evidence of each time bin of each trial (trials x time bins): the number of
    high tones minus the number of low tones, from cloud_of_tones_levels. NaN
    where there was no sound.
    """
    half = levels.shape[1] // 2
    present = np.where(np.isnan(levels), np.nan, levels > 0)
    return present[:, half:].sum(axis=1) - present[:, :half].sum(axis=1)


# the number of tones of each kind, in auditory_real_statistics: "'high_tones': {'number_of_tones': 32, ..."
_NUMBER_OF_TONES = re.compile(r"""['"](high|low)_tones['"]: ?\{['"]number_of_tones['"]: ?(\d+)""")


def tone_counts(statistics: Iterable[Any]) -> pd.DataFrame:
    """
    Number of low and high tones of each trial of the cloud of tones, from the
    auditory_real_statistics column (text, as saved, or dictionaries). Much
    lighter than reading the tones themselves (cloud_of_tones_levels).

    Returns a dataframe with the index of statistics (if it has one) and the
    columns low_tones and high_tones; NaN in the trials without a cloud of
    tones.
    """
    index = statistics.index if isinstance(statistics, pd.Series) else None
    counts = []
    for value in statistics:
        found = dict(_NUMBER_OF_TONES.findall(str(value))) if isinstance(value, (str, dict)) else {}
        counts.append([float(found.get("low", np.nan)), float(found.get("high", np.nan))])
    return pd.DataFrame(counts, columns=["low_tones", "high_tones"], index=index, dtype=float).reindex(
        columns=["low_tones", "high_tones"]
    )


def choices_by_tone_counts(
    df: pd.DataFrame,
    n_groups: int = 5,
    difficulty: Optional[str] = "hard",
    by: Optional[str] = None,
    min_trials: int = 100,
) -> pd.DataFrame:
    """
    How often the subject goes left, from the trials with the fewest to the
    trials with the most low tones, and the same for the high tones. A
    subject that listens to a kind of tones changes its choices with their
    number; one that ignores them gives a flat line.

    Only the cloud-of-tones trials of one difficulty (default "hard", where
    both numbers change the most; None: all). The groups (of equal size) are
    made within each rewarded side, and the two sides are averaged. Otherwise
    the trials with more high tones would also be those with fewer low tones,
    and a subject that only listens to the low tones would seem to use the
    high ones too.

    Args:
        df: prepared trials, with stimulus_modality, difficulty, correct_side,
            first_choice and auditory_real_statistics.
        n_groups: number of groups, from fewest (0) to most tones.
        by: a column to compute it for each value (e.g. "subject").
        min_trials: trials needed on each rewarded side.

    Returns one row per (by), tones ("low", "high") and group: left (% of
    left choices, mean of the two sides), tones_mean (mean number of those
    tones) and trials. Empty if there are not enough trials.
    """
    trials = df[df["stimulus_modality"].eq("auditory-cot") & df["first_choice"].isin(["left", "right"])]
    if difficulty is not None:
        trials = trials[trials["difficulty"] == difficulty]
    counts = tone_counts(trials["auditory_real_statistics"])
    trials = trials.assign(low=counts["low_tones"].to_numpy(), high=counts["high_tones"].to_numpy())
    trials = trials.dropna(subset=["low", "high"])
    keys = [by] if by is not None else []
    rows = []
    for key, group in trials.groupby(keys, observed=True) if keys else [((), trials)]:
        for tones in ("low", "high"):
            sides = []
            for _, side in group.groupby("correct_side", observed=True):
                if len(side) < max(min_trials, n_groups):
                    continue
                order = pd.qcut(side[tones].rank(method="first"), n_groups, labels=False).to_numpy()
                sides.append(
                    side.groupby(order).agg(
                        left=("first_choice", lambda c: 100 * (c == "left").mean()),
                        tones_mean=(tones, "mean"),
                        trials=(tones, "size"),
                    )
                )
            if len(sides) < 2:
                continue  # both sides are needed
            both = (
                pd.concat(sides)
                .groupby(level=0)
                .agg(left=("left", "mean"), tones_mean=("tones_mean", "mean"), trials=("trials", "sum"))
            )
            both = both.rename_axis("group").reset_index().assign(tones=tones)
            if keys:
                both[by] = key[0] if isinstance(key, tuple) else key
            rows.append(both)
    columns = keys + ["tones", "group", "left", "tones_mean", "trials"]
    return pd.concat(rows, ignore_index=True)[columns] if rows else pd.DataFrame(columns=columns)
