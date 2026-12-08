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
    for changes in ({"ask_size":0},{"provenance":"indicative"},{"bid":3}):
        assert evaluate(D,[quote(D["decision_at"],1.9,2,**changes)])["state"]=="unresolved"

def test_predecision_quote_not_entry():
    assert evaluate(D,[quote("2026-12-08T14:59:59+00:00",1.9,2)])["state"]=="unresolved"
