"""Psychometric curve: logistic with independent left and right lapses."""

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from lecilab_behavior_analysis.common import column_checker


# Define the lapse logistic function with independent lapses for left and right
def lapse_logistic_independent(params, x, y):
    lapse_left, lapse_right, beta, x0 = params
    # Ensure lapse rates are within [0, 0.5]
    lapse_left = np.clip(lapse_left, 0, 0.5)
    lapse_right = np.clip(lapse_right, 0, 0.5)
    # Predicted probabilities
    p_left = lapse_left + (1 - lapse_left - lapse_right) / (1 + np.exp(-beta * (x - x0)))
    # never exactly 0 or 1, or the log gives -inf and the fit stops
    p_left = np.clip(p_left, 1e-9, 1 - 1e-9)
    # Negative log-likelihood
    nll = -np.sum(y * np.log(p_left) + (1 - y) * np.log(1 - p_left))
    return nll


def fit_lapse_logistic_independent(x, y, initial_params=None):
    """
    Fit a lapse logistic model with independent lapses for left and right choices.

    Args:
        x (np.array): Independent variable (e.g., stimulus intensity).
        y (np.array): Dependent variable (e.g., choice probabilities).
        initial_params (list, optional): Initial guess for the parameters [lapse_left, lapse_right, beta, x0].

    Returns:
        tuple: Fitted parameters and the minimized negative log-likelihood.
    """
    # trials without a choice (or without a stimulus value) are left out: a
    # single NaN makes the likelihood NaN, and the fit stays at its first guess
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]

    bounds = [(0, 0.5), (0, 0.5), (None, None), (None, None)]
    if initial_params is not None:
        starts = [initial_params]
    else:
        # several slopes, for stimuli on any scale (e.g. evidence from -1 to 1)
        spread = np.std(x) if len(x) > 1 and np.std(x) > 0 else 1.0
        starts = [[0.05, 0.05, slope / spread, np.median(x)] for slope in (0.5, 2, 8)]
    fits = [minimize(lapse_logistic_independent, start, args=(x, y), bounds=bounds) for start in starts]
    good = [f for f in fits if f.success and np.isfinite(f.fun)]
    if not good:
        warnings.warn("The psychometric fit did not converge; the curve may be wrong.", stacklevel=2)
        good = [f for f in fits if np.isfinite(f.fun)] or fits
    result = min(good, key=lambda f: f.fun)

    # Extract fitted parameters
    lapse_left, lapse_right, beta, x0 = result.x
    # print(f"Lapse Left: {lapse_left}, Lapse Right: {lapse_right}, Slope (Beta): {beta}, PSE (x0): {x0}")

    # Generate predictions
    xs = np.linspace(x.min(), x.max(), 100).reshape(-1, 1)
    p_left = lapse_left + (1 - lapse_left - lapse_right) / (1 + np.exp(-beta * (xs - x0)))
    return p_left, (lapse_left, lapse_right, beta, x0)


def psychometric_curve_fitting_params(df: pd.DataFrame, x, y, valueType="discrete", bins=6):
    column_checker(df, required_columns={x, y})
    df_copy = df.copy(deep=True)
    if valueType == "discrete":
        if 0 in df_copy[x].unique():
            # if there are 0s in the data, we need to add a small value to avoid log(0)
            df_copy[x + "_fit"] = df_copy[x]
            df_copy[x + "_fit"].replace(0, 0.0001, inplace=True)
        df_copy[x + "_fit"] = np.sign(df_copy[x]) * (np.log(abs(df_copy[x])).round(4))
    else:
        # bin the continuous values when valueType is not discrete
        # each value is replaced by the mean of its bin (bins may be empty,
        # e.g. sound levels never close to 0)
        bin_groups = pd.cut(df_copy[x], bins=bins)
        df_copy[x + "_fit"] = df_copy[x].groupby(bin_groups, observed=True).transform("mean").astype(float)
    p_left, params = fit_lapse_logistic_independent(df_copy[x + "_fit"], df_copy[y])
    return p_left, params
