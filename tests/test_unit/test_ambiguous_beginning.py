from lecilab_behavior_analysis import data_format_changes as dfc


def test_ambiguous_beginning_never_applied_before_deployment(monkeypatch):
    assert not dfc.ambiguous_beginning_applied("2026-01-01")
    monkeypatch.setattr(dfc, "AMBIGUOUS_BEGINNING_SINCE", "2027-01-10")
    assert not dfc.ambiguous_beginning_applied("2027-01-09")
    assert dfc.ambiguous_beginning_applied("2027-01-10 12:00")
