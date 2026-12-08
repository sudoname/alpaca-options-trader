from oracle.ml.policy_validation import compare
from oracle.ml.validation_bundle import run

def test_paired_zero_days_and_stress():
    r=compare([dict(decision_id="x",session="a",baseline=1,challenger=5,
                    baseline_stress=0,challenger_stress=2)],{"a":True,"b":True})
    assert r["paired_mean"]==2 and r["positive_stressed"]
    assert r["promotion"]=="blocked"

def test_unverified_session_blocks():
    assert compare([],{"a":False})["status"]=="insufficient_evidence"

def test_bundle_missing_inputs(tmp_path):
    src=tmp_path/"export"
    src.mkdir()
    r=run(src,tmp_path/"reports",.65,.01,3600)
    assert r["input_unchanged"]
    assert all(x["status"]=="blocked" for x in r["tasks"].values())
