from oracle.ml.policy_validation import compare
from oracle.ml.validation_bundle import run

def test_paired_zero_days_and_stress():
    r=compare([dict(decision_id="x",session="a",baseline=1,challenger=5,
                    baseline_stress=0,challenger_stress=2)],{"a":True,"b":True})
    assert r["paired_mean"]==2 and r["positive_stressed"]
    assert r["promotion"]=="blocked"

def test_unverified_session_blocks():
    assert compare([],{"a":False})["status"]=="insufficient_evidence"

def test_bootstrap_ci_interpolated_quantiles():
    from oracle.ml.policy_validation import _quantile
    vals=list(range(2000))  # sorted 0..1999
    assert abs(_quantile(vals,.025)-49.975)<1e-9
    assert abs(_quantile(vals,.975)-1949.025)<1e-9
    assert _quantile(vals,0)==0 and _quantile(vals,1)==1999

def test_bootstrap_ci_brackets_mean():
    rows=[dict(decision_id=f"d{i}",session=f"s{i}",baseline=0,challenger=v,
               baseline_stress=0,challenger_stress=v)
          for i,v in enumerate([1,2,3,4,5,6,7,8])]
    sessions={f"s{i}":True for i in range(8)}
    r=compare(rows,sessions)
    assert r["paired_lower_95"]<=r["paired_mean"]<=r["paired_upper_95"]
    assert r["paired_lower_95"]<r["paired_upper_95"]

def test_bundle_missing_inputs(tmp_path):
    src=tmp_path/"export"
    src.mkdir()
    r=run(src,tmp_path/"reports",.65,.01,3600)
    assert r["input_unchanged"]
    assert all(x["status"]=="blocked" for x in r["tasks"].values())
