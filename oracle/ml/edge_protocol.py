"""Immutable edge-tournament protocol manifest (schema edge_protocol.v1).

Freezes, BEFORE the first scoring run, everything the tournament depends
on: model identities (registry entries plus artifact/manifest SHA-256s),
dataset fingerprints (exporter manifest plus inference/outcomes JSONL),
arm definitions with predeclared decision rules and thresholds, the
immutable exit policy, execution-cost assumptions with the full friction
family, and the preregistered statistical plan.

``verify_protocol`` re-hashes every referenced file so a scoring run can
prove nothing changed before and after it executed.  Fail closed: any
missing file, missing registry entry, train/eval overlap, or hash
mismatch raises :class:`ProtocolError`.

Predeclared decisions recorded here and never changed after scoring:

* lightgbm arm uses a documented direction gate (``p_up - p_down >= delta``
  for calls, ``p_down - p_up >= delta`` for puts, on the underlying's 60m
  direction with the training neutral band).  ``generate_scenarios`` does
  not consume direction probabilities and fabricating quantiles from them
  is forbidden, so probability-conditioned scenario valuation is NOT
  available for a direction-only model.
* ensemble arm is forecast-conditioned valuation; because members do not
  share a quantile ladder the conditioning is realized-vol only (the
  quantile remap is skipped by the existing machinery and that skip is
  recorded in scenario metadata).
* Bonferroni family: paired deltas (5 challengers x 3 frictions = 15)
  plus absolute-profitability intervals (6 arms x 3 frictions = 18),
  total 33 simultaneous intervals.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

from oracle.ml import registry as reg

SCHEMA_VERSION = "edge_protocol.v1"

ARM_MODEL_IDS = {
    "neural_network": "mlp_60m_v2",
    "lightgbm": "gbm_60m_edge_v1",
    "ensemble": "ensemble_60m_edge_v1",
}
CHALLENGERS = ("black_scholes", "crr", "neural_network", "lightgbm",
               "ensemble")
ARMS = ("control",) + CHALLENGERS


class ProtocolError(Exception):
    """Protocol construction or verification failed; fail closed."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _require_file(path: str, what: str) -> str:
    if not path or not os.path.exists(path):
        raise ProtocolError(f"{what} missing: {path!r}")
    return reg.sha256_file(path)


def _load_json(path: str, what: str) -> Dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        raise ProtocolError(f"unreadable {what} {path!r}: {e}") from e


def _model_block(registry_path: str, model_id: str) -> Dict[str, Any]:
    entry = reg.get_model(registry_path, model_id)
    if entry is None:
        raise ProtocolError(f"registry entry missing: {model_id!r}")
    checksums = dict(entry.get("checksums") or {})
    manifest_path = entry.get("manifest_path")
    if not manifest_path or not checksums.get("manifest"):
        raise ProtocolError(f"{model_id!r} has no pinned manifest")
    actual = _require_file(manifest_path, f"{model_id} manifest")
    if actual != checksums["manifest"]:
        raise ProtocolError(
            f"{model_id!r} manifest hash {actual[:12]} != registry pin "
            f"{checksums['manifest'][:12]}")
    artifact_path = entry.get("artifact_path")
    if artifact_path:
        art = _require_file(artifact_path, f"{model_id} artifact")
        pinned = checksums.get("artifact")
        if pinned and art != pinned:
            raise ProtocolError(
                f"{model_id!r} artifact hash {art[:12]} != registry pin "
                f"{pinned[:12]}")
    return {
        "model_id": model_id,
        "kind": entry.get("kind"),
        "artifact_path": artifact_path,
        "manifest_path": manifest_path,
        "checksums": checksums,
        "git_sha_registered": entry.get("git_sha"),
        "registered_utc": entry.get("registered_utc"),
        "notes": entry.get("notes"),
    }


def _train_window(block: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """(last training-information session, provenance detail) for a model."""
    doc = _load_json(block["manifest_path"], f"{block['model_id']} manifest")
    if block["kind"] == "ensemble":
        return "", {"members": doc.get("members")}
    meta = doc.get("meta") or doc  # gbm artifacts nest under meta
    train = list(meta.get("train_sessions") or [])
    val = meta.get("val_session")
    vals = val if isinstance(val, list) else ([val] if val else [])
    sessions = sorted(set(train) | {v for v in vals if v})
    if not sessions:
        raise ProtocolError(
            f"{block['model_id']!r} manifest lacks train_sessions")
    return sessions[-1], {"train_sessions": train, "val_session": val}


def build_protocol(registry_path: str, export_dir: str, out_path: str, *,
                   model_ids: Optional[Dict[str, str]] = None,
                   direction_gate_delta: float = 0.10,
                   frictions: Tuple[float, ...] = (1.0, 1.5, 2.0),
                   fee_per_contract: float = 0.65,
                   slippage_per_share: float = 0.01,
                   n_boot: int = 20000, seed: int = 42,
                   alpha: float = 0.05) -> Tuple[Dict[str, Any], str]:
    """Build, validate and write the frozen protocol.  Returns
    ``(manifest, sha256 of the written file)``."""
    model_ids = dict(ARM_MODEL_IDS if model_ids is None else model_ids)

    export_manifest_path = os.path.join(export_dir, "manifest.json")
    inference_path = os.path.join(export_dir, "inference.jsonl")
    outcomes_path = os.path.join(export_dir, "outcomes.jsonl")
    export_sha = _require_file(export_manifest_path, "export manifest")
    export = _load_json(export_manifest_path, "export manifest")
    files = {
        "export_manifest": {"path": export_manifest_path,
                            "sha256": export_sha},
        "inference": {"path": inference_path,
                      "sha256": _require_file(inference_path,
                                              "inference dataset")},
        "outcomes": {"path": outcomes_path,
                     "sha256": _require_file(outcomes_path,
                                             "outcomes dataset")},
    }
    # cross-check against the exporter's own recorded output hashes
    for name in ("inference", "outcomes"):
        recorded = ((export.get("outputs") or {}).get(name) or {}).get(
            "sha256")
        if recorded != files[name]["sha256"]:
            raise ProtocolError(
                f"{name} hash does not match the export manifest: "
                f"{files[name]['sha256'][:12]} != {str(recorded)[:12]}")

    sessions = sorted((export.get("sessions") or {}).keys())
    if not sessions:
        raise ProtocolError("export manifest lists no sessions")
    eval_start = sessions[0]

    models: Dict[str, Any] = {}
    for arm, model_id in model_ids.items():
        block = _model_block(registry_path, model_id)
        last, detail = _train_window(block)
        if last and last >= eval_start:
            raise ProtocolError(
                f"{model_id!r} training information ends {last}, overlaps "
                f"evaluation window starting {eval_start}")
        block["training"] = detail
        block["last_train_session"] = last or None
        models[arm] = block
    ens_members = (models.get("ensemble", {}).get("training") or {}).get(
        "members")
    expected = sorted(model_ids[a] for a in ("neural_network", "lightgbm"))
    if models.get("ensemble") and sorted(ens_members or []) != expected:
        raise ProtocolError(
            f"ensemble members {ens_members!r} != predeclared {expected!r}")

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": _utc_now(),
        "git_sha": reg.current_git_sha(),
        "registry": {"path": registry_path},
        "dataset": {
            "export_config": export.get("config"),
            "files": files,
            "sessions": export.get("sessions"),
            "date_range": export.get("date_range"),
            "rows": ((export.get("outputs") or {}).get("inference")
                     or {}).get("rows"),
        },
        "models": models,
        "arms": {
            "control": {
                "decision_rule": "trade_every_accepted_candidate",
                "basis": ("exported candidates ARE the frozen Oracle "
                          "pipeline's recorded decisions; the control "
                          "replays them unmodified"),
            },
            "black_scholes": {
                "decision_rule": "ev_positive_after_costs",
                "valuation": "bs_mark_matrix",
                "forecast": None,
            },
            "crr": {
                "decision_rule": "ev_positive_after_costs",
                "valuation": "crr_mark_matrix",
                "forecast": None,
                "shared_with_bs": ["scenarios", "common_random_numbers",
                                   "iv_calibration", "exit_rules",
                                   "execution_assumptions"],
            },
            "neural_network": {
                "decision_rule": "ev_positive_after_costs",
                "valuation": "bs_mark_matrix",
                "forecast": model_ids["neural_network"],
                "conditioning": "rv_scale_plus_quantile_remap",
            },
            "lightgbm": {
                "decision_rule": "direction_gate",
                "delta": direction_gate_delta,
                "gate": ("call: p_up - p_down >= delta; "
                         "put: p_down - p_up >= delta"),
                "forecast": model_ids["lightgbm"],
                "label_basis": ("underlying 60m log-return direction, "
                                "neutral band 0.001 (training labels)"),
                "rationale": ("direction-only model: no validated "
                              "probability-conditioned scenario method "
                              "exists and quantiles are never fabricated"),
            },
            "ensemble": {
                "decision_rule": "ev_positive_after_costs",
                "valuation": "bs_mark_matrix",
                "forecast": model_ids["ensemble"],
                "conditioning": ("rv_scale_only: members lack a shared "
                                 "quantile ladder so the remap is skipped "
                                 "by construction and recorded"),
            },
        },
        "exit_policy": (export.get("config") or {}).get("exit_policy"),
        "execution": {
            "fee_per_contract": fee_per_contract,
            "slippage_per_share": slippage_per_share,
            "frictions": list(frictions),
        },
        "statistics": {
            "method": "paired_session_block_bootstrap_vs_control",
            "n_boot": n_boot,
            "seed": seed,
            "alpha": alpha,
            "challengers": list(CHALLENGERS),
            "include_zero_trade_sessions": True,
            "family": {
                "paired_intervals": len(CHALLENGERS) * len(frictions),
                "absolute_intervals": len(ARMS) * len(frictions),
                "total_comparisons": (len(CHALLENGERS) + len(ARMS))
                * len(frictions),
                "correction": "bonferroni",
            },
            "insufficient_data_rule":
                "fewer than 2 sessions -> status insufficient_sessions",
        },
        "promotion_gates": {
            "enabled": False,
            "oos_expectancy_positive": True,
            "absolute_ci_lower_positive": True,
            "paired_ci_vs_control_lower_positive": True,
            "profit_factor_min": 1.2,
            "positive_at_friction": 1.5,
            "min_completed_trades": 200,
            "min_forward_paper_sessions": 30,
        },
        "integrity": {
            "verify_hashes_pre_and_post_scoring": True,
            "no_retraining_after_freeze": True,
            "no_threshold_changes_after_freeze": True,
            "refusals_recorded_never_substituted": True,
        },
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    return manifest, reg.sha256_file(out_path)


def _referenced_files(manifest: Dict[str, Any]) -> Dict[str, Tuple[str, str]]:
    """name -> (path, expected sha256) for every hash-pinned file."""
    out: Dict[str, Tuple[str, str]] = {}
    for name, blk in (manifest.get("dataset", {}).get("files") or {}).items():
        out[f"dataset.{name}"] = (blk["path"], blk["sha256"])
    for arm, blk in (manifest.get("models") or {}).items():
        cks = blk.get("checksums") or {}
        if blk.get("manifest_path") and cks.get("manifest"):
            out[f"models.{arm}.manifest"] = (blk["manifest_path"],
                                             cks["manifest"])
        if blk.get("artifact_path") and cks.get("artifact"):
            out[f"models.{arm}.artifact"] = (blk["artifact_path"],
                                             cks["artifact"])
    return out


def verify_protocol(path: str) -> Dict[str, Any]:
    """Re-hash every file the protocol pins.  Raises ProtocolError on any
    missing file or mismatch; returns a verification summary."""
    sha = _require_file(path, "protocol manifest")
    manifest = _load_json(path, "protocol manifest")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ProtocolError(
            f"unexpected schema_version {manifest.get('schema_version')!r}")
    mismatches = []
    checked = {}
    for name, (fpath, expected) in sorted(
            _referenced_files(manifest).items()):
        if not os.path.exists(fpath):
            mismatches.append(f"{name}: missing {fpath!r}")
            continue
        actual = reg.sha256_file(fpath)
        checked[name] = actual
        if actual != expected:
            mismatches.append(
                f"{name}: {actual[:12]} != pinned {expected[:12]}")
    if mismatches:
        raise ProtocolError("; ".join(mismatches))
    return {"protocol_path": path, "protocol_sha256": sha,
            "verified_at_utc": _utc_now(), "files_checked": checked}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--registry", required=True)
    b.add_argument("--export-dir", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--direction-gate-delta", type=float, default=0.10)
    v = sub.add_parser("verify")
    v.add_argument("protocol")
    args = p.parse_args(argv)
    if args.cmd == "build":
        manifest, sha = build_protocol(
            args.registry, args.export_dir, args.out,
            direction_gate_delta=args.direction_gate_delta)
        print(json.dumps({"out": args.out, "sha256": sha,
                          "models": {a: m["model_id"] for a, m in
                                     manifest["models"].items()}}, indent=2))
    else:
        print(json.dumps(verify_protocol(args.protocol), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
