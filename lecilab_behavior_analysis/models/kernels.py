"""
Which tones drive the choices: psychophysical kernels of the cloud of tones.

The kernels are the weights of a logistic regression of the choice (left)
on the tones of the trial (Hyafil et al. 2023, eLife 12:e84045):

    P(left) = logistic(side and difficulty + weights x tones + last trial)

- **Residual tones.** In an easy left trial there are many high tones and
  the mouse goes left, at every moment of the sound. What tells about a
  single tone is the random variation: two trials of the same side and
  difficulty, one with one more tone here by chance. So each tone count is
  the count minus its mean in the trials of the same side and difficulty,
  and the model also has one term per side and difficulty.
- **Last trial.** Two columns: the last choice (+1 left, -1 right) if it was
  rewarded, and the same if it was not, so that history does not end up in
  the weights of the tones.
- A weight of 0.1 means that one more tone multiplies the odds of going left
  by about 1.1; with high tones on the left, the high tones should be above 0
  and the low tones below 0.

Use them on the trials of one subject, with the levels of
metrics.sound.cloud_of_tones_levels (the same rows, in the same order).
"""

from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

# how the task makes the cloud of tones: a new tone every 20 ms, 50 ms after the poke
TONE_STEP = 0.02
SOUND_START = 0.05


def residuals(x: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """x (trials x columns) minus its mean in the trials of the same group."""
    x = pd.DataFrame(np.asarray(x, dtype=float).reshape(len(x), -1))
    return (x - x.groupby(np.asarray(groups)).transform("mean")).to_numpy()


def kernel_inputs(df: pd.DataFrame, levels: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    What every kernel needs, from the trials of one subject and their tones.

    Returns (use, tones, nuisance, left):

    - use: the trials that can be used (a side choice and a complete sound),
    - tones: True where there was a tone, of those trials (trials x frequencies x time bins),
    - nuisance: one column per side and difficulty and the two columns of the last trial,
    - left: the choice was left.
    """
    choice = df["first_choice"].astype(object)
    same = pd.Series(True, index=df.index)
    if "session" in df.columns:
        same = df["session"].eq(df["session"].shift())
    if "trial" in df.columns:
        same &= df["trial"].eq(df["trial"].shift() + 1)
    previous = choice.shift().map({"left": 1.0, "right": -1.0}).where(same).fillna(0).to_numpy()
    rewarded = df["correct"].shift().where(same).eq(True).to_numpy()  # timeouts (None): not rewarded
    use = choice.isin(["left", "right"]).to_numpy() & ~np.isnan(levels).any(axis=(1, 2))
    condition = (df["difficulty"].astype(str) + df["correct_side"].astype(str)).to_numpy()[use]
    conditions = pd.get_dummies(condition).to_numpy(float)
    nuisance = np.c_[conditions, previous[use] * rewarded[use], previous[use] * ~rewarded[use]]
    return use, levels[use] > 0, nuisance, choice.eq("left").to_numpy()[use]


def _groups(df: pd.DataFrame, use: np.ndarray) -> np.ndarray:
    return (df["difficulty"].astype(str) + df["correct_side"].astype(str)).to_numpy()[use]


def _fit(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    model = LogisticRegression(solver="newton-cholesky", max_iter=200)
    return model.fit(np.asarray(x, dtype=float), y).coef_[0]


def frequency_kernel(df: pd.DataFrame, levels: np.ndarray, frequencies: np.ndarray) -> pd.Series:
    """
    Weight of each frequency on the choice (tones of the whole sound), for
    one subject. Above 0: one more tone of that frequency pushes to the left.
    Index: frequency in kHz.
    """
    use, tones, nuisance, left = kernel_inputs(df, levels)
    counts = residuals(tones.sum(axis=2), _groups(df, use))
    weights = _fit(np.c_[counts, nuisance], left)[: counts.shape[1]]
    return pd.Series(weights, index=pd.Index(np.asarray(frequencies) / 1000, name="kHz"), name="weight")


def temporal_kernel(df: pd.DataFrame, levels: np.ndarray, bins: Optional[int] = None) -> pd.DataFrame:
    """
    Weight of the low and of the high tones of each moment of the sound on
    the choice, for one subject. The first half of the frequencies are the
    low tones. bins: the first time bins to use (default: all).

    Returns one row per time bin: ms (middle of the tone, from the start of
    the sound), low and high (weights; with high tones on the left, low
    below 0 and high above 0 when the subject uses them).
    """
    use, tones, nuisance, left = kernel_inputs(df, levels)
    tones = tones[:, :, :bins] if bins else tones
    half = tones.shape[1] // 2
    groups = _groups(df, use)
    low, high = residuals(tones[:, :half].sum(axis=1), groups), residuals(tones[:, half:].sum(axis=1), groups)
    n = low.shape[1]
    weights = _fit(np.c_[low, high, nuisance], left)
    ms = (np.arange(n) * TONE_STEP + 0.015) * 1000
    return pd.DataFrame({"ms": ms, "low": weights[:n], "high": weights[n : 2 * n]})
