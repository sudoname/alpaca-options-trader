from oracle.ml.counterfactual_integrity import evaluate

D = {"decision_at":"2026-12-08T15:00:00+00:00","contract":"X","qty":1}
def quote(t,bid,ask,**kw):
    return dict({"contract":"X","ts":t,"observed_at":t,"bid":bid,"ask":ask,
                 "bid_size":1,"ask_size":1,"provenance":"opra"},**kw)

def test_executable_costs():
    r=evaluate(D,[quote(D["decision_at"],1.9,2),
                  quote("2026-12-08T16:00:00+00:00",2.5,2.6)])
    assert r["state"]=="quote_replayed"
    assert abs(r["net_usd"]-46.7)<1e-8

def test_late_exit_unresolved():
    assert evaluate(D,[quote(D["decision_at"],1.9,2),
        quote("2026-12-08T16:01:00+00:00",2.5,2.6)])["state"]=="unresolved"

def test_invalid_depth_and_feed():
    for q in (quote(D["decision_at"],1.9,2,ask_size=0),
              quote(D["decision_at"],1.9,2,provenance="indicative"),
              quote(D["decision_at"],3,2)):  # crossed: bid > ask
        assert evaluate(D,[q])["state"]=="unresolved"

def test_predecision_quote_not_entry():
    assert evaluate(D,[quote("2026-12-08T14:59:59+00:00",1.9,2)])["state"]=="unresolved"

def test_indicative_provenance_whitelisted_and_labeled():
    qs=[quote(D["decision_at"],1.9,2,provenance="indicative_latest"),
        quote("2026-12-08T16:00:00+00:00",2.5,2.6,provenance="indicative_latest")]
    r=evaluate(D,qs,allowed_provenance=("indicative_latest",))
    assert r["state"]=="quote_replayed"
    assert r["evidence_grade"]=="indicative_feed_replay"
    assert r["quote_provenance"]==["indicative_latest"]
    assert abs(r["net_usd"]-46.7)<1e-8

def test_opra_grade_and_multiplier_metadata():
    qs=[quote(D["decision_at"],1.9,2),
        quote("2026-12-08T16:00:00+00:00",2.5,2.6)]
    r=evaluate(dict(D,multiplier=10),qs)
    assert r["evidence_grade"]=="consolidated_feed_replay"
    assert r["multiplier"]==10
    assert abs(r["gross_usd"]-(2.49-2.01)*10)<1e-8

def test_invalid_multiplier_rejected():
    import pytest
    for m in (0,-100,float("nan"),True,"100"):
        with pytest.raises(ValueError):
            evaluate(dict(D,multiplier=m),[])

def test_unresolved_carries_audit_context():
    r=evaluate(D,[quote(D["decision_at"],1.9,2,provenance="indicative_latest")])
    assert r["reason"]=="entry_quote_or_depth_missing"
    assert r["usable_quotes"]==0 and r["quotes_supplied"]==1
    r=evaluate(D,[quote(D["decision_at"],1.9,2)])
    assert r["reason"]=="fixed_horizon_exit_missing"
    assert r["usable_quotes"]==1 and "target_exit_at" in r
