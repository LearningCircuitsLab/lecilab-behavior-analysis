"""The cloud of tones of the trials as an array (metrics.sound)."""

import numpy as np
import pytest

from lecilab_behavior_analysis.metrics.sound import cloud_of_tones_levels, get_timebin_evidence, tones_evidence

LOW, HIGH = [5000.0, 6000.0], [20000.0, 30000.0]


def _sound(bins, low=LOW, high=HIGH):
    """A cloud of tones as saved by the task; bins: the loudness of (low, low, high, high) in each time bin."""
    return {
        "high_tones": {f"time_{t}": dict(zip(high, b[2:])) for t, b in enumerate(bins)},
        "low_tones": {f"time_{t}": dict(zip(low, b[:2])) for t, b in enumerate(bins)},
    }


def test_cloud_of_tones_levels():
    long = _sound([(60.5, 0.0, 0.0, 70.0), (0.0, 1e-05, 0.0, 0.0), (0.0, 61.0, 0.0, 0.0)])
    short = _sound([(0.0, 0.0, 65.0, 66.0)])
    levels, frequencies = cloud_of_tones_levels([str(long), None, "{'left': 50.0}", short])
    assert frequencies.tolist() == LOW + HIGH
    assert levels.shape == (4, 4, 3)
    np.testing.assert_allclose(levels[0], [[60.5, 0, 0], [0, 1e-05, 61], [0, 0, 0], [70, 0, 0]], rtol=1e-6)
    assert np.isnan(levels[1:3]).all()  # no cloud of tones
    assert levels[3, :, 0].tolist() == [0, 0, 65, 66] and np.isnan(levels[3, :, 1:]).all()  # shorter
    evidence = tones_evidence(levels)
    np.testing.assert_array_equal(evidence[0], [0, -1, -1])
    np.testing.assert_array_equal(evidence[3], [2, np.nan, np.nan])


def test_no_clouds_of_tones():
    levels, frequencies = cloud_of_tones_levels([None, np.nan, ""])
    assert levels.shape == (3, 0, 0) and len(frequencies) == 0


def test_different_frequencies_are_an_error():
    bins = [(60.0, 0.0, 0.0, 0.0)]
    with pytest.raises(ValueError, match="different frequencies"):
        cloud_of_tones_levels([str(_sound(bins)), str(_sound(bins, low=[4000.0, 6000.0]))])


def test_same_values_as_reading_the_text(raw_trials):
    """On real trials, saved by the task."""
    trials = raw_trials[raw_trials["auditory_stimulus"].astype(str).str.contains("high_tones")].head(200)
    assert len(trials)
    levels, _ = cloud_of_tones_levels(trials["auditory_stimulus"])
    evidence = tones_evidence(levels)
    for text, level, trial_evidence in zip(trials["auditory_stimulus"], levels, evidence):
        sound = eval(text)
        expected = [
            list(sound["low_tones"][t].values()) + list(sound["high_tones"][t].values()) for t in sound["low_tones"]
        ]
        np.testing.assert_allclose(level[:, : len(expected)].T, expected, rtol=1e-6)
        np.testing.assert_array_equal(trial_evidence[: len(expected)], get_timebin_evidence(sound))
