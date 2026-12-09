"""Integrity tests for the frozen edge-tournament protocol and scorer.

Covers: build/verify round-trip, tamper detection on every pinned file
class, freeze-time train/eval-overlap rejection, ensemble-member pinning,
export hash cross-checks, unpinned-manifest rejection, and the scoring
core (forecasts recorded, refusals recorded verbatim and never
substituted, duplicate/naive/non-numeric row rejection, registry
divergence after freeze).

Run: python -m unittest tests.test_edge_protocol
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from typing import Any, Dict

from oracle.ml import registry as reg
from oracle.ml.edge_protocol import (ProtocolError, build_protocol,
                                     verify_protocol)
from oracle.ml.edge_score import (ScoringError, _load_providers, score_rows)
from oracle.ml.forecast import ForecastUnavailable

MODEL_IDS = {"neural_network": "mlp_t", "lightgbm": "gbm_t",
             "ensemble": "ens_t"}


def _write(path: str, data: Any) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        if isinstance(data, (dict, list)):
            json.dump(data, f, sort_keys=True)
        else:
            f.write(data)
    return reg.sha256_file(path)


class Fixture:
    """A complete, valid on-disk protocol input set under one tmpdir."""

    def __init__(self, root: str, *, val_session: str = "2026-11-02",
                 members=None) -> None:
        self.root = root
        j = lambda *p: os.path.join(root, *p)  # noqa: E731

        # --- export dir -------------------------------------------------
        self.export_dir = j("export")
        inf_rows = [
            {"decision_id": "d1", "candidate_id": "c1",
             "session": "2026-12-01", "kind": "candidate",
             "decision_at": "2026-12-01T15:00:00+00:00",
             "contract": {"symbol": "SPY261218C00735000", "right": "call"},
             "features": {"quote_mid": 1.5, "rv_session": 0.002,
                          "iv": None}},
            {"decision_id": "d2", "candidate_id": "c2",
             "session": "2026-12-01", "kind": "candidate",
             "decision_at": "2026-12-01T15:30:00+00:00",
             "contract": {"symbol": "SPY261218P00730000", "right": "put"},
             "features": {"quote_mid": 2.0, "rv_session": None,
                          "iv": None}},
        ]
        inf_sha = _write(j("export", "inference.jsonl"),
                         "".join(json.dumps(r) + "\n" for r in inf_rows))
        out_sha = _write(j("export", "outcomes.jsonl"),
                         json.dumps({"decision_id": "d1"}) + "\n"
                         + json.dumps({"decision_id": "d2"}) + "\n")
        self.export_manifest = {
            "config": {"underlying": "SPY",
                       "exit_policy": {"type": "time_exit",
                                       "horizon_minutes": 60.0}},
            "sessions": {"2026-12-01": 2},
            "date_range": ["2026-12-01", "2026-12-01"],
            "outputs": {"inference": {"rows": 2, "sha256": inf_sha},
                        "outcomes": {"rows": 2, "sha256": out_sha}},
        }
        _write(j("export", "manifest.json"), self.export_manifest)
        self.inference_rows = inf_rows

        # --- model files -------------------------------------------------
        mlp_art = j("models", "mlp.pt")
        a_mlp = _write(mlp_art, "fake-mlp-weights")
        mlp_man = j("models", "mlp_manifest.json")
        m_mlp = _write(mlp_man, {"train_sessions": ["2026-11-01"],
                                 "val_session": val_session})
        gbm = j("models", "gbm.json")
        m_gbm = _write(gbm, {"meta": {"train_sessions": ["2026-11-01"],
                                      "val_session": [val_session]},
                             "payload": {"kind":
                                         "lightgbm_multiclass_direction"}})
        ens_man = j("models", "ens_manifest.json")
        m_ens = _write(ens_man, {"members": list(members) if members
                                 is not None else ["mlp_t", "gbm_t"],
                                 "horizon": "60m"})

        # --- registry -----------------------------------------------------
        self.registry_path = j("registry.json")
        self.registry = {
            "schema_version": 1, "champion_id": None, "history": [],
            "models": {
                "mlp_t": {"model_id": "mlp_t", "kind": "neural",
                          "artifact_path": mlp_art,
                          "manifest_path": mlp_man,
                          "checksums": {"artifact": a_mlp,
                                        "manifest": m_mlp},
                          "git_sha": "x", "registered_utc": "t",
                          "notes": ""},
                "gbm_t": {"model_id": "gbm_t", "kind": "classical",
                          "artifact_path": gbm, "manifest_path": gbm,
                          "checksums": {"artifact": m_gbm,
                                        "manifest": m_gbm},
                          "git_sha": "x", "registered_utc": "t",
                          "notes": ""},
                "ens_t": {"model_id": "ens_t", "kind": "ensemble",
                          "artifact_path": None,
                          "manifest_path": ens_man,
                          "checksums": {"manifest": m_ens},
                          "git_sha": "x", "registered_utc": "t",
                          "notes": ""},
            },
        }
        _write(self.registry_path, self.registry)
        self.out_path = j("protocol.json")

    def build(self) -> Dict[str, Any]:
        manifest, _sha = build_protocol(
            self.registry_path, self.export_dir, self.out_path,
            model_ids=dict(MODEL_IDS))
        return manifest


class ProtocolBuildVerifyTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.fx = Fixture(self._td.name)

    def test_build_and_verify_roundtrip(self) -> None:
        manifest = self.fx.build()
        summary = verify_protocol(self.fx.out_path)
        self.assertEqual(sorted(manifest["models"]),
                         ["ensemble", "lightgbm", "neural_network"])
        self.assertEqual(manifest["arms"]["lightgbm"]["delta"], 0.10)
        self.assertEqual(
            manifest["statistics"]["family"]["total_comparisons"], 33)
        self.assertFalse(manifest["promotion_gates"]["enabled"])
        self.assertEqual(manifest["exit_policy"]["horizon_minutes"], 60.0)
        # every pinned file was re-hashed
        self.assertGreaterEqual(len(summary["files_checked"]), 7)

    def test_verify_detects_tampered_model_artifact(self) -> None:
        self.fx.build()
        art = self.fx.registry["models"]["mlp_t"]["artifact_path"]
        _write(art, "tampered-weights")
        with self.assertRaisesRegex(ProtocolError, "models.neural_network"):
            verify_protocol(self.fx.out_path)

    def test_verify_detects_tampered_dataset(self) -> None:
        self.fx.build()
        _write(os.path.join(self.fx.export_dir, "inference.jsonl"),
               '{"decision_id": "evil"}\n')
        with self.assertRaisesRegex(ProtocolError, "dataset.inference"):
            verify_protocol(self.fx.out_path)

    def test_verify_detects_missing_file(self) -> None:
        self.fx.build()
        os.remove(self.fx.registry["models"]["gbm_t"]["artifact_path"])
        with self.assertRaisesRegex(ProtocolError, "missing"):
            verify_protocol(self.fx.out_path)

    def test_build_rejects_training_overlap(self) -> None:
        fx = Fixture(os.path.join(self._td.name, "ovl"),
                     val_session="2026-12-01")  # == eval start
        with self.assertRaisesRegex(ProtocolError, "overlaps"):
            fx.build()

    def test_build_rejects_ensemble_member_mismatch(self) -> None:
        fx = Fixture(os.path.join(self._td.name, "mem"),
                     members=["mlp_t", "someone_else"])
        with self.assertRaisesRegex(ProtocolError, "ensemble members"):
            fx.build()

    def test_build_rejects_missing_registry_entry(self) -> None:
        ids = dict(MODEL_IDS, lightgbm="ghost")
        with self.assertRaisesRegex(ProtocolError, "registry entry missing"):
            build_protocol(self.fx.registry_path, self.fx.export_dir,
                           self.fx.out_path, model_ids=ids)

    def test_build_rejects_export_hash_mismatch(self) -> None:
        bad = dict(self.fx.export_manifest)
        bad["outputs"] = json.loads(json.dumps(bad["outputs"]))
        bad["outputs"]["inference"]["sha256"] = "0" * 64
        _write(os.path.join(self.fx.export_dir, "manifest.json"), bad)
        with self.assertRaisesRegex(ProtocolError,
                                    "does not match the export manifest"):
            self.fx.build()

    def test_build_rejects_unpinned_manifest(self) -> None:
        self.fx.registry["models"]["mlp_t"]["checksums"].pop("manifest")
        _write(self.fx.registry_path, self.fx.registry)
        with self.assertRaisesRegex(ProtocolError, "no pinned manifest"):
            self.fx.build()

    def test_build_rejects_tampered_registered_artifact(self) -> None:
        _write(self.fx.registry["models"]["gbm_t"]["artifact_path"],
               '{"meta": {"train_sessions": ["2026-11-01"]}}')
        with self.assertRaisesRegex(ProtocolError, "hash"):
            self.fx.build()


class _StubForecast:
    def __init__(self, model_id: str) -> None:
        self.model_id = model_id

    def to_dict(self) -> Dict[str, Any]:
        return {"available": True, "model_id": self.model_id,
                "p_down": 0.2, "p_neutral": 0.3, "p_up": 0.5}


class _StubProvider:
    def __init__(self, model_id: str, fail_reason: str = "") -> None:
        self.model_id = model_id
        self.fail_reason = fail_reason
        self.calls = []

    def forecast(self, features, *, as_of):
        self.calls.append((dict(features), as_of))
        if self.fail_reason:
            raise ForecastUnavailable(self.fail_reason, "stub",
                                      self.model_id)
        return _StubForecast(self.model_id)


class ScoreRowsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.fx = Fixture(self._td.name)

    def test_forecasts_and_refusals_recorded_never_substituted(self) -> None:
        ok = _StubProvider("m_ok")
        bad = _StubProvider("m_bad", fail_reason="FEATURES_ALL_MISSING")
        records, counts = score_rows(self.fx.inference_rows,
                                     {"m_ok": ok, "m_bad": bad})
        self.assertEqual(len(records), 2)
        self.assertEqual(counts["rows"], 2)
        self.assertEqual(counts["m_ok"],
                         {"available": 2, "unavailable": {}})
        self.assertEqual(counts["m_bad"]["available"], 0)
        self.assertEqual(counts["m_bad"]["unavailable"],
                         {"FEATURES_ALL_MISSING": 2})
        rec = records[0]
        self.assertTrue(rec["forecasts"]["m_ok"]["available"])
        refusal = rec["forecasts"]["m_bad"]
        self.assertFalse(refusal["available"])
        self.assertEqual(refusal["reason"], "FEATURES_ALL_MISSING")
        # no outcome fields leak into scoring records
        self.assertNotIn("outcome", rec)
        self.assertNotIn("entry", rec)
        self.assertNotIn("exit", rec)
        # providers received tz-aware as_of and None-preserving features
        feats, as_of = ok.calls[0]
        self.assertIsNotNone(as_of.tzinfo)
        self.assertIsNone(feats["iv"])
        self.assertEqual(feats["quote_mid"], 1.5)

    def test_rejects_duplicate_decision_id(self) -> None:
        rows = [self.fx.inference_rows[0], self.fx.inference_rows[0]]
        with self.assertRaisesRegex(ScoringError, "duplicate decision_id"):
            score_rows(rows, {"m": _StubProvider("m")})

    def test_rejects_naive_decision_at(self) -> None:
        row = dict(self.fx.inference_rows[0],
                   decision_at="2026-12-01T15:00:00")
        with self.assertRaisesRegex(ScoringError, "naive"):
            score_rows([row], {"m": _StubProvider("m")})

    def test_rejects_missing_decision_id(self) -> None:
        row = dict(self.fx.inference_rows[0])
        row.pop("decision_id")
        with self.assertRaisesRegex(ScoringError, "decision_id"):
            score_rows([row], {"m": _StubProvider("m")})

    def test_rejects_non_numeric_feature(self) -> None:
        row = json.loads(json.dumps(self.fx.inference_rows[0]))
        row["features"]["quote_mid"] = "NaN-ish-text"
        with self.assertRaisesRegex(ScoringError, "non-numeric feature"):
            score_rows([row], {"m": _StubProvider("m")})

    def test_structural_inf_bin_edges_serialized_not_fatal(self) -> None:
        class _CifStub(_StubProvider):
            def forecast(self, features, *, as_of):
                fc = _StubForecast(self.model_id)
                d = fc.to_dict()
                d["cif_bin_edges_min"] = [0.0, 1.0, float("inf")]
                fc.to_dict = lambda: d
                return fc

        records, _ = score_rows([self.fx.inference_rows[0]],
                                {"m": _CifStub("m")})
        edges = records[0]["forecasts"]["m"]["cif_bin_edges_min"]
        self.assertEqual(edges, [0.0, 1.0, "inf"])
        json.dumps(records[0], allow_nan=False)  # strictly serializable

    def test_non_finite_probability_fails_closed(self) -> None:
        class _NanStub(_StubProvider):
            def forecast(self, features, *, as_of):
                fc = _StubForecast(self.model_id)
                d = fc.to_dict()
                d["p_up"] = float("nan")
                fc.to_dict = lambda: d
                return fc

        with self.assertRaisesRegex(ScoringError, "non-finite value"):
            score_rows([self.fx.inference_rows[0]], {"m": _NanStub("m")})

    def test_load_providers_rejects_post_freeze_registry_divergence(
            self) -> None:
        manifest = self.fx.build()
        # mutate the registry AFTER the freeze: re-pin mlp_t to new hashes
        self.fx.registry["models"]["mlp_t"]["checksums"]["artifact"] = (
            "f" * 64)
        _write(self.fx.registry_path, self.fx.registry)
        with self.assertRaisesRegex(ScoringError, "diverged"):
            _load_providers(manifest)


if __name__ == "__main__":
    unittest.main()
