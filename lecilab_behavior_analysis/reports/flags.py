"""
Which numbers of the tables of the daily report are coloured, and why.

Red is "look at this mouse today" and orange "keep an eye on it". The
performance has a gradient instead, from red (chance) to green (learned).
To change a limit, change it here: the tables and the text under them read
these values.
"""

from typing import List, Optional

import numpy as np
import pandas as pd

RED = "#c62828"
ORANGE = "#e07b00"
GREEN = "#2e7d32"

# below (red, orange)
WATER_UL = (400, 500)
SESSIONS = (1, 2)
TRIALS = (100, 150)
# as a fraction of the usual value of the same mouse (its previous 7 days)
TRIALS_OF_USUAL = (0.5, 0.7)
WEIGHT_OF_USUAL = (0.90, 0.93)
# the scale is suspicious if the weight of every mouse of a box changed more than this
SCALE_CHANGE = 0.20
# above (red, orange): fraction of the choices to the same side
SIDE_BIAS = (0.75, 0.65)
# with fewer choices, the bias says little
MIN_CHOICES_FOR_BIAS = 20
# performance: all red and all green
PERFORMANCE_RANGE = (0.50, 0.85)
# days of data that a mouse needs to have a usual value
MIN_DAYS_FOR_USUAL = 3


def _worst(colors: List[Optional[str]]) -> Optional[str]:
    """Red before orange before nothing."""
    return next((color for color in (RED, ORANGE) if color in colors), None)


def _below(value: float, limits: tuple) -> Optional[str]:
    """The colour of a value that is bad if low. A missing value (NaN) has no colour."""
    red, orange = limits
    return RED if value < red else ORANGE if value < orange else None


def flag_water(microliters: float) -> Optional[str]:
    return _below(microliters, WATER_UL)


def flag_sessions(sessions: float) -> Optional[str]:
    return _below(sessions, SESSIONS)


def flag_trials(trials: float, usual: float = np.nan) -> Optional[str]:
    """Few trials, or few for this mouse (usual: its trials in a normal day, NaN if not known)."""
    of_usual = trials / usual if usual > 0 else np.nan
    return _worst([_below(trials, TRIALS), _below(of_usual, TRIALS_OF_USUAL)])


def flag_weight(grams: float, usual: float = np.nan) -> Optional[str]:
    """Lost weight, against the usual weight of the mouse (NaN if not known)."""
    return _below(grams / usual, WEIGHT_OF_USUAL) if usual > 0 else None


def flag_side_bias(left_choices: float, choices: float) -> Optional[str]:
    """Most of the choices to the same side. left_choices: as a fraction."""
    if not choices >= MIN_CHOICES_FOR_BIAS:
        return None
    red, orange = SIDE_BIAS
    to_one_side = max(left_choices, 1 - left_choices)
    return RED if to_one_side > red else ORANGE if to_one_side > orange else None


def performance_color(performance: float) -> Optional[str]:
    """From red (chance) through orange to green. performance: as a fraction."""
    if pd.isna(performance):
        return None
    low, high = PERFORMANCE_RANGE
    position = float(np.clip((performance - low) / (high - low), 0, 1))
    # the middle colour is the orange of the flags: yellow is hard to read on white
    red_orange_green = [[int(c[i : i + 2], 16) for i in (1, 3, 5)] for c in (RED, ORANGE, GREEN)]
    rgb = [round(np.interp(position, [0, 0.5, 1], channel)) for channel in zip(*red_orange_green)]
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def percent(fraction: float) -> str:
    return f"{100 * fraction:.0f}%"


def health_legend() -> str:
    """What the colours of the last 24 hours mean."""
    return (
        f"<b>Red</b> (orange: close to it): water under {WATER_UL[0]} μl; no sessions; under {TRIALS[0]} trials, "
        f"or under {percent(TRIALS_OF_USUAL[0])} of the usual;<br>weight {percent(1 - WEIGHT_OF_USUAL[0])} "
        "below the usual. Usual: the previous 7 days of the same mouse."
    )


def performance_legend() -> str:
    """What the colours of the last days mean."""
    low, high = PERFORMANCE_RANGE
    return (
        f"Performance from <b>red</b> ({percent(low)}, chance) to <b>green</b> ({percent(high)} or more). "
        f"Side: where most of the choices go, red over {percent(SIDE_BIAS[0])}.<br>"
        f"Trials red under {TRIALS[0]}, or under {percent(TRIALS_OF_USUAL[0])} of the usual (previous 7 days). "
        "Orange: close to red."
    )
