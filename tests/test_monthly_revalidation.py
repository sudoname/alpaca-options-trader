"""Tests for monthly_revalidation (drift detection vs bundle_dec08).

Covers summary extraction, the alarm taxonomy (integrity/verdict alarms vs
no-alarm numeric drift), export assembly (overlay, missing sources, sqlite
journal flip), and consistency of the committed baseline with the local
PR #3 bundle when artifacts are present.
"""

import copy
import json
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import monthly_revalidation as mr  # noqa: E402

BASELINE_PATH = ROOT / "deploy" / "revalidation_baseline_dec08.json"
LOCAL_BUNDLE = ROOT / "artifacts" / "pr3_validation" / "bundle_dec08"


def make_clean_summary():
    """A summary shape that produces zero alarms against itself."""
    return {
        "manifest.json": {
            "input_unchanged": True,
            "promotion": "blocked",
            "tasks.broker_truth.status": "executed",
            "tasks.gbm.status": "executed",
            "tasks.execution.status": "executed",
            "tasks.morning.status": "executed",
            "tasks.counterfactual.status": "executed",
        },
        "broker_truth.json": {
            "sum_after_order_fees": 0.0,
            "unallocated_account_fees": 49.24,
            "counts.fill_backed_fee_unknown": 31,
        },
        "gbm/profitability_verdict.json": {
            "status": "COMPLETE",
            "promotion.verdict": "INSUFFICIENT_EVIDENCE",
            "gbm.net_pnl_1x": 20.884937,
            "gbm.net_pnl_1_5x": -327.672595,
            "sessions": 10,
            "eligible_opportunities": 690,
        },
        "execution.json": {
            "status": "MODELLED_QUOTE_SCENARIO",
            "n_candidates": 21,
            "n_paired_resolved": 19,
            "market_pnl_on_paired": -1224.88,
            "limit_pnl_on_paired": -1224.88,
        },
        "counterfactual.json": {
            "promotion": "blocked",
            "opportunities": 16,
            "resolved": 9,
            "resolved_subset_net_usd": -476.70,
        },
    }


def write_bundle(tmp_path, summary):
    """Materialize a bundle dir whose files reproduce ``summary``."""
    bundle = tmp_path / "bundle"
    bundle.mkdir()

    def nest(flat):
        out = {}
        for dotted, val in flat.items():
            cur = out
            parts = dotted.split(".")
            for p in parts[:-1]:
                cur = cur.setdefault(p, {})
            cur[parts[-1]] = val
        return out

    for rel, flat in summary.items():
        p = bundle / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(nest(flat)))
    return bundle


class TestGetPath:
    def test_simple(self):
        assert mr._get_path({"a": 1}, "a") == 1

    def test_nested(self):
        assert mr._get_path({"a": {"b": {"c": 3}}}, "a.b.c") == 3

    def test_missing_returns_none(self):
        assert mr._get_path({"a": {}}, "a.b") is None

    def test_non_dict_intermediate(self):
        assert mr._get_path({"a": [1, 2]}, "a.b") is None


class TestValuesDiffer:
    def test_numeric_within_atol(self):
        assert not mr._values_differ(1.0, 1.005, 0.01)

    def test_numeric_beyond_atol(self):
        assert mr._values_differ(1.0, 1.02, 0.01)

    def test_int_float_mix(self):
        assert not mr._values_differ(21, 21.0, 0.01)

    def test_bool_not_numeric(self):
        # Bools skip the atol branch: True vs 1.005 is a strict != compare
        # (differs), not an |a-b|<=atol pass.
        assert mr._values_differ(True, 1.005, 0.01)
        assert not mr._values_differ(True, True, 0.01)
        assert mr._values_differ(True, False, 0.01)

    def test_strings(self):
        assert mr._values_differ("blocked", "promoted", 0.01)
        assert not mr._values_differ("blocked", "blocked", 0.01)

    def test_none_vs_value(self):
        assert mr._values_differ(None, 0.0, 0.01)


class TestExtractSummary:
    def test_round_trip(self, tmp_path):
        want = make_clean_summary()
        bundle = write_bundle(tmp_path, want)
        got = mr.extract_summary(bundle)
        assert got == want

    def test_missing_file_all_none(self, tmp_path):
        bundle = tmp_path / "bundle"
        bundle.mkdir()
        got = mr.extract_summary(bundle)
        for rel, paths in mr.KEY_PATHS.items():
            assert set(got[rel]) == set(paths)
            assert all(v is None for v in got[rel].values())

    def test_invalid_json_all_none(self, tmp_path):
        bundle = tmp_path / "bundle"
        bundle.mkdir()
        (bundle / "manifest.json").write_text("{not json")
        got = mr.extract_summary(bundle)
        assert all(v is None for v in got["manifest.json"].values())


class TestCompareToBaseline:
    def test_identical_clean(self):
        s = make_clean_summary()
        diff = mr.compare_to_baseline(s, copy.deepcopy(s))
        assert diff["changed"] == []
        assert diff["alarms"] == []

    def test_numeric_drift_changes_but_no_alarm(self):
        base = make_clean_summary()
        cur = copy.deepcopy(base)
        cur["counterfactual.json"]["resolved"] = 14
        cur["counterfactual.json"]["resolved_subset_net_usd"] = -612.5
        cur["execution.json"]["n_candidates"] = 35
        diff = mr.compare_to_baseline(cur, base)
        assert len(diff["changed"]) == 3
        assert diff["alarms"] == []

    def test_input_changed_alarm(self):
        base = make_clean_summary()
        cur = copy.deepcopy(base)
        cur["manifest.json"]["input_unchanged"] = False
        diff = mr.compare_to_baseline(cur, base)
        assert "input_changed" in diff["alarms"]

    def test_input_missing_alarm(self):
        base = make_clean_summary()
        cur = copy.deepcopy(base)
        cur["manifest.json"]["input_unchanged"] = None
        diff = mr.compare_to_baseline(cur, base)
        assert "input_changed" in diff["alarms"]

    def test_task_not_executed_alarm(self):
        base = make_clean_summary()
        cur = copy.deepcopy(base)
        cur["manifest.json"]["tasks.morning.status"] = "blocked"
        diff = mr.compare_to_baseline(cur, base)
        assert "task_not_executed:morning" in diff["alarms"]

    def test_promotion_not_blocked_manifest(self):
        base = make_clean_summary()
        cur = copy.deepcopy(base)
        cur["manifest.json"]["promotion"] = "allowed"
        diff = mr.compare_to_baseline(cur, base)
        assert "promotion_not_blocked:manifest.json" in diff["alarms"]

    def test_promotion_not_blocked_counterfactual(self):
        base = make_clean_summary()
        cur = copy.deepcopy(base)
        cur["counterfactual.json"]["promotion"] = None
        diff = mr.compare_to_baseline(cur, base)
        assert "promotion_not_blocked:counterfactual.json" in diff["alarms"]

    def test_verdict_drift_alarm(self):
        base = make_clean_summary()
        cur = copy.deepcopy(base)
        cur["gbm/profitability_verdict.json"]["promotion.verdict"] = "PROMOTE"
        diff = mr.compare_to_baseline(cur, base)
        assert "verdict_drift:INSUFFICIENT_EVIDENCE->PROMOTE" in diff["alarms"]

    def test_verdict_drift_is_also_a_change(self):
        base = make_clean_summary()
        cur = copy.deepcopy(base)
        cur["gbm/profitability_verdict.json"]["promotion.verdict"] = "PROMOTE"
        diff = mr.compare_to_baseline(cur, base)
        keys = [(c["file"], c["key"]) for c in diff["changed"]]
        assert ("gbm/profitability_verdict.json", "promotion.verdict") in keys


class TestAssembleExport:
    def _base(self, tmp_path):
        base = tmp_path / "base_export"
        base.mkdir()
        (base / "candidates.jsonl").write_text("{}\n")
        (base / "quote_ticks").mkdir()
        (base / "quote_ticks" / "old.json").write_text("{}")
        return base

    def test_rejects_existing_export_dir(self, tmp_path):
        base = self._base(tmp_path)
        dst = tmp_path / "export"
        dst.mkdir()
        with pytest.raises(ValueError):
            mr.assemble_export(base, {}, dst)

    def test_plain_copy_no_refresh(self, tmp_path):
        base = self._base(tmp_path)
        dst = tmp_path / "export"
        res = mr.assemble_export(base, {}, dst)
        assert (dst / "candidates.jsonl").read_text() == "{}\n"
        assert res == {"refreshed": [], "missing_sources": []}

    def test_file_overlay(self, tmp_path):
        base = self._base(tmp_path)
        src = tmp_path / "live.csv"
        src.write_text("fresh")
        dst = tmp_path / "export"
        res = mr.assemble_export(base, {"account_activities.csv": str(src)}, dst)
        assert (dst / "account_activities.csv").read_text() == "fresh"
        assert res["refreshed"] == ["account_activities.csv"]

    def test_dir_overlay_replaces_subtree(self, tmp_path):
        base = self._base(tmp_path)
        src = tmp_path / "live_ticks"
        src.mkdir()
        (src / "new.json").write_text("{}")
        dst = tmp_path / "export"
        mr.assemble_export(base, {"quote_ticks": str(src)}, dst)
        assert (dst / "quote_ticks" / "new.json").is_file()
        assert not (dst / "quote_ticks" / "old.json").exists()

    def test_missing_source_recorded(self, tmp_path):
        base = self._base(tmp_path)
        dst = tmp_path / "export"
        res = mr.assemble_export(
            base, {"research_ledger.db": str(tmp_path / "nope.db")}, dst)
        assert res["missing_sources"] == ["research_ledger.db"]
        assert res["refreshed"] == []
        # base content untouched
        assert (dst / "candidates.jsonl").is_file()

    def test_db_journal_flipped_to_delete(self, tmp_path):
        base = self._base(tmp_path)
        src = tmp_path / "ledger.db"
        con = sqlite3.connect(src)
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("CREATE TABLE t (x)")
        con.commit()
        con.close()
        dst = tmp_path / "export"
        mr.assemble_export(base, {"research_ledger.db": str(src)}, dst)
        con = sqlite3.connect(dst / "research_ledger.db")
        mode = con.execute("PRAGMA journal_mode").fetchone()[0]
        con.close()
        assert mode.lower() == "delete"
        # source untouched (still WAL)
        con = sqlite3.connect(src)
        assert con.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        con.close()


class TestFrozenParams:
    def test_match_pr3_invocation(self):
        assert mr.FROZEN_PARAMS == {
            "fee_per_side": 0.65,
            "slippage": 0.01,
            "horizon_seconds": 1800,
            "allowed_provenance": "indicative_latest",
        }


class TestMainEndToEnd:
    """main() with the frozen orchestrator stubbed out."""

    def _setup(self, tmp_path, monkeypatch, run_impl):
        base = tmp_path / "base_export"
        base.mkdir()
        (base / "candidates.jsonl").write_text("{}\n")
        refresh = tmp_path / "refresh.json"
        refresh.write_text("{}")
        baseline = tmp_path / "baseline.json"
        baseline.write_text(json.dumps(make_clean_summary()))
        work = tmp_path / "work"

        import oracle.ml.validation_bundle as vb
        monkeypatch.setattr(vb, "run", run_impl)
        return ["--base-export", str(base), "--refresh", str(refresh),
                "--baseline", str(baseline), "--workdir", str(work),
                "--stamp", "t1"], work

    def _clean_run(self):
        summary = make_clean_summary()

        def run_impl(export, out, fee, slippage, horizon,
                     allowed_provenance=None, timeout_seconds=None):
            assert fee == 0.65 and slippage == 0.01 and horizon == 1800
            assert allowed_provenance == "indicative_latest"
            write_bundle_into(Path(out), summary)
        return run_impl

    def test_clean_run_exit0_and_export_removed(self, tmp_path, monkeypatch,
                                                capsys):
        argv, work = self._setup(tmp_path, monkeypatch, self._clean_run())
        rc = mr.main(argv)
        assert rc == 0
        assert not (work / "export_t1").exists()
        assert (work / "bundle_t1").is_dir()
        report = json.loads((work / "drift_t1.json").read_text())
        assert report["alarms"] == []
        line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert line["alarms"] == []

    def test_keep_export_flag(self, tmp_path, monkeypatch):
        argv, work = self._setup(tmp_path, monkeypatch, self._clean_run())
        rc = mr.main(argv + ["--keep-export"])
        assert rc == 0
        assert (work / "export_t1").is_dir()

    def test_alarm_run_exit2(self, tmp_path, monkeypatch):
        bad = make_clean_summary()
        bad["manifest.json"]["tasks.gbm.status"] = "blocked"

        def run_impl(export, out, *a, **k):
            write_bundle_into(Path(out), bad)
        argv, work = self._setup(tmp_path, monkeypatch, run_impl)
        rc = mr.main(argv)
        assert rc == 2
        report = json.loads((work / "drift_t1.json").read_text())
        assert "task_not_executed:gbm" in report["alarms"]

    def test_orchestrator_failure_exit3_keeps_export(self, tmp_path,
                                                     monkeypatch, capsys):
        def run_impl(export, out, *a, **k):
            raise RuntimeError("boom")
        argv, work = self._setup(tmp_path, monkeypatch, run_impl)
        rc = mr.main(argv)
        assert rc == 3
        assert (work / "export_t1").is_dir()  # kept for debugging

    def test_missing_base_export_exit3(self, tmp_path, monkeypatch):
        argv, _ = self._setup(tmp_path, monkeypatch, self._clean_run())
        argv[1] = str(tmp_path / "nope")
        assert mr.main(argv) == 3


def write_bundle_into(bundle, summary):
    """write_bundle, but into an existing path the orchestrator was given."""
    bundle.mkdir(parents=True, exist_ok=True)

    def nest(flat):
        out = {}
        for dotted, val in flat.items():
            cur = out
            parts = dotted.split(".")
            for p in parts[:-1]:
                cur = cur.setdefault(p, {})
            cur[parts[-1]] = val
        return out

    for rel, flat in summary.items():
        p = bundle / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(nest(flat)))


class TestCommittedBaseline:
    def test_baseline_file_exists_and_is_clean(self):
        baseline = json.loads(BASELINE_PATH.read_text())
        # Baseline compared to itself: no changes, no alarms.
        diff = mr.compare_to_baseline(baseline, copy.deepcopy(baseline))
        assert diff["changed"] == []
        assert diff["alarms"] == []
        man = baseline["manifest.json"]
        assert man["promotion"] == "blocked"
        assert man["input_unchanged"] is True
        gbm = baseline["gbm/profitability_verdict.json"]
        assert gbm["promotion.verdict"] == "INSUFFICIENT_EVIDENCE"

    def test_baseline_covers_all_key_paths(self):
        baseline = json.loads(BASELINE_PATH.read_text())
        assert set(baseline) == set(mr.KEY_PATHS)
        for rel, paths in mr.KEY_PATHS.items():
            assert set(baseline[rel]) == set(paths)

    @pytest.mark.skipif(not LOCAL_BUNDLE.is_dir(),
                        reason="private pr3 artifacts not present")
    def test_baseline_matches_local_bundle(self):
        baseline = json.loads(BASELINE_PATH.read_text())
        current = mr.extract_summary(LOCAL_BUNDLE)
        diff = mr.compare_to_baseline(current, baseline)
        assert diff["changed"] == []
        assert diff["alarms"] == []
