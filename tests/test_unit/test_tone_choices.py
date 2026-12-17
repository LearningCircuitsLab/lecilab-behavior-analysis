"""Choices by the number of tones, and the tone kernels (metrics.sound, models.kernels)."""

import numpy as np
import pandas as pd

from lecilab_behavior_analysis.metrics.sound import choices_by_tone_counts, tone_counts
from lecilab_behavior_analysis.models.kernels import frequency_kernel, temporal_kernel


def _statistics(low, high):
    return str({"high_tones": {"number_of_tones": high, "x": 0.1}, "low_tones": {"number_of_tones": low, "x": 0.2}})


def test_tone_counts():
    counts = tone_counts(
        pd.Series(
            [_statistics(4, 32), None, {"high_tones": {"number_of_tones": 1}, "low_tones": {"number_of_tones": 2}}],
            index=[5, 6, 7],
        )
    )
    assert counts.index.tolist() == [5, 6, 7]
    assert counts.loc[5].tolist() == [4, 32] and counts.loc[6].isna().all() and counts.loc[7].tolist() == [2, 1]


def _simulated(n=6000, seed=0):
    """A subject that only listens to the low tones (many low tones: right)."""
    rng = np.random.default_rng(seed)
    side = rng.choice(["left", "right"], n)
    low = rng.poisson(np.where(side == "left", 15, 20))
    high = rng.poisson(np.where(side == "left", 20, 15))
    p_left = 1 / (1 + np.exp(0.3 * (low - 17.5)))
    choice = np.where(rng.random(n) < p_left, "left", "right")
    return pd.DataFrame(
        {
            "stimulus_modality": "auditory-cot",
            "difficulty": "hard",
            "correct_side": side,
            "first_choice": choice,
            "auditory_real_statistics": [_statistics(int(a), int(b)) for a, b in zip(low, high)],
            "subject": "M1",
        }
    )


def test_choices_by_tone_counts_ignores_unused_tones():
    table = choices_by_tone_counts(_simulated(), by="subject")
    low = table[table.tones == "low"].sort_values("group")["left"].to_numpy()
    high = table[table.tones == "high"].sort_values("group")["left"].to_numpy()
    assert low[0] - low[-1] > 20  # more low tones: fewer left choices
    assert abs(high[-1] - high[0]) < 6  # within each side, the high tones do not matter
    assert set(table.columns) == {"subject", "tones", "group", "left", "tones_mean", "trials"}
    assert choices_by_tone_counts(_simulated(n=50)).empty


def test_kernels_find_the_weights():
    rng = np.random.default_rng(1)
    n, bins = 8000, 10
    side = rng.choice(["left", "right"], n)
    p_high = np.where(side == "left", 0.6, 0.4)[:, None, None]
    high = rng.random((n, 2, bins)) < p_high
    low = rng.random((n, 2, bins)) < 1 - p_high
    levels = np.concatenate([low, high], axis=1) * 65.0
    drive = 0.4 * high[:, :, :5].sum((1, 2)) - 0.4 * low[:, :, :5].sum((1, 2))  # only the first 5 bins count
    choice = np.where(rng.random(n) < 1 / (1 + np.exp(-drive)), "left", "right")
    df = pd.DataFrame(
        {
            "first_choice": choice,
            "correct_side": side,
            "difficulty": "hard",
            "correct": choice == side,
            "session": 1,
            "trial": np.arange(n),
        }
    )
    frequency = frequency_kernel(df, levels, np.array([5e3, 6e3, 2e4, 3e4]))
    assert (frequency.iloc[:2] < -0.1).all() and (frequency.iloc[2:] > 0.1).all()
    time = temporal_kernel(df, levels)
    assert (time["high"][:5] > 0.25).all() and (time["low"][:5] < -0.25).all()  # 0.4 per tone
    assert time["high"][5:].abs().max() < 0.2


def test_psychometric_fit_ignores_trials_without_a_choice():
    from lecilab_behavior_analysis.models.psychometric import fit_lapse_logistic_independent

    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, 500)
    y = (rng.random(500) < 0.03 + 0.94 / (1 + np.exp(-5 * x))).astype(float)
    y[10] = np.nan  # a trial without a side choice
    _, (lapse_left, lapse_right, beta, x0) = fit_lapse_logistic_independent(x, y)
    assert beta > 3  # the first guess is 1: a fit that did not move stays there
    assert abs(x0) < 0.3
