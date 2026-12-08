import pytest
from oracle.ml.counterfactual_report import report

def test_missing_quotes_withhold_full_profit():
    d={"decision_id":"a","decision_at":"2026-12-08T15:00:00Z","contract":"X","qty":1}
    r=report([d],[])
    assert r["unresolved"]==1 and r["full_net_usd"] is None
    assert r["promotion"]=="blocked"

def test_duplicate_rejected():
    d={"decision_id":"a","decision_at":"2026-12-08T15:00:00Z","contract":"X","qty":1}
    with pytest.raises(ValueError):
        report([d,d],[])
