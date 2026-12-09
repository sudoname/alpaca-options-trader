"""Frozen-model scoring over the exported inference dataset.

Reads the immutable protocol manifest (:mod:`oracle.ml.edge_protocol`),
verifies every referenced hash BEFORE and AFTER scoring, loads each arm's
registered model through :func:`oracle.ml.forecast.provider_from_registry`
(checksum-verified, train-overlap and staleness guarded), and writes one
forecast record per candidate to ``forecasts.jsonl``.

Refusals (:class:`ForecastUnavailable`) are recorded verbatim and never
substituted.  No outcome fields are read or written here: predictions are
frozen before any join with outcomes.

Note on reproducibility: ``Forecast.to_dict`` includes wall-clock fields
(``generated_at``, ``latency_ms``) so the JSONL hash pins this specific
frozen run rather than being bit-identical across runs; the prediction
fields themselves are deterministic for fixed inputs and weights.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple

from oracle.ml import registry as reg
from oracle.ml.edge_protocol import ProtocolError, verify_protocol
from oracle.ml.forecast import ForecastUnavailable, provider_from_registry

SCHEMA_VERSION = "edge_scores.v1"


class ScoringError(Exception):
    """Scoring integrity failure; fail closed."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_as_of(value: Any) -> datetime:
    if not isinstance(value, str) or not value:
        raise ScoringError(f"row has no usable decision_at: {value!r}")
    text = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as e:
        raise ScoringError(f"unparseable decision_at {value!r}: {e}") from e
    if dt.tzinfo is None:
        raise ScoringError(f"naive decision_at {value!r}; tz-aware required")
    return dt


def _features(row: Dict[str, Any]) -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {}
    for name, val in (row.get("features") or {}).items():
        if val is None:
            out[name] = None
        else:
            try:
                out[name] = float(val)
            except (TypeError, ValueError) as e:
                raise ScoringError(
                    f"non-numeric feature {name}={val!r} in "
                    f"{row.get('decision_id')!r}") from e
    return out


#: dict keys whose values are structural model metadata where +/-inf is
#: expected (CIF ladder edges end at infinity).  Non-finite floats under
#: these keys are serialized as strings; anywhere else they fail closed.
_INF_OK_KEY_PREFIXES = ("cif_bin_edges",)


def _json_safe(obj: Any, *, inf_ok: bool = False, path: str = "") -> Any:
    """Return a strictly-JSON-serializable copy.  Non-finite floats are
    stringified only inside structural fields (``cif_bin_edges*``); any
    other NaN/inf indicates corrupted inference and raises."""
    if isinstance(obj, dict):
        return {k: _json_safe(v,
                              inf_ok=inf_ok or str(k).startswith(
                                  _INF_OK_KEY_PREFIXES),
                              path=f"{path}.{k}")
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v, inf_ok=inf_ok, path=f"{path}[{i}]")
                for i, v in enumerate(obj)]
    if isinstance(obj, float) and (obj != obj or obj in (float("inf"),
                                                         float("-inf"))):
        if inf_ok:
            return str(obj)
        raise ScoringError(f"non-finite value {obj!r} at {path}")
    return obj


def score_rows(rows: Iterable[Dict[str, Any]],
               providers: Dict[str, Any],
               ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Score every inference row with every provider.

    ``providers`` maps model_id -> object exposing
    ``forecast(features, *, as_of) -> Forecast`` (raising
    ``ForecastUnavailable`` on refusal).  Returns ``(records, counts)``;
    each record carries either the forecast dict or the refusal dict per
    model — refusals are never substituted.  Reads NO outcome fields.
    """
    counts: Dict[str, Any] = {
        mid: {"available": 0, "unavailable": {}} for mid in providers}
    records: List[Dict[str, Any]] = []
    seen_ids = set()
    for row in rows:
        decision_id = row.get("decision_id")
        if not decision_id:
            raise ScoringError("inference row lacks decision_id")
        if decision_id in seen_ids:
            raise ScoringError(f"duplicate decision_id {decision_id!r}")
        seen_ids.add(decision_id)
        as_of = _parse_as_of(row.get("decision_at"))
        feats = _features(row)
        forecasts: Dict[str, Any] = {}
        for model_id, provider in providers.items():
            try:
                fc = provider.forecast(feats, as_of=as_of).to_dict()
                forecasts[model_id] = _json_safe(
                    fc, path=f"{decision_id}:{model_id}")
                counts[model_id]["available"] += 1
            except ForecastUnavailable as e:
                forecasts[model_id] = e.to_dict()
                reasons = counts[model_id]["unavailable"]
                reasons[e.reason] = reasons.get(e.reason, 0) + 1
        records.append({
            "schema_version": SCHEMA_VERSION,
            "decision_id": decision_id,
            "candidate_id": row.get("candidate_id"),
            "session": row.get("session"),
            "kind": row.get("kind"),
            "as_of": row.get("decision_at"),
            "contract": row.get("contract"),
            "forecasts": forecasts,
        })
    counts["rows"] = len(records)
    return records, counts


def _load_providers(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Load every forecast-bearing arm model, cross-checking that the
    CURRENT registry pins still equal the protocol-frozen checksums (the
    registry may mutate after freeze; the protocol may not)."""
    registry_path = (manifest.get("registry") or {}).get("path")
    if not registry_path:
        raise ScoringError("protocol lacks registry path")
    blocks = sorted((manifest.get("models") or {}).items())
    # first pass: every frozen pin must still match the live registry
    # BEFORE any model is loaded (the registry may mutate after freeze;
    # the protocol may not).
    for _arm, block in blocks:
        model_id = block["model_id"]
        entry = reg.get_model(registry_path, model_id)
        if entry is None:
            raise ScoringError(f"registry entry vanished: {model_id!r}")
        if dict(entry.get("checksums") or {}) != dict(
                block.get("checksums") or {}):
            raise ScoringError(
                f"registry checksums for {model_id!r} diverged from the "
                f"frozen protocol; refusing to score")
    providers: Dict[str, Any] = {}
    for _arm, block in blocks:
        model_id = block["model_id"]
        if model_id not in providers:
            providers[model_id] = provider_from_registry(
                registry_path, model_id)
    return providers


def run_scoring(protocol_path: str, out_dir: str) -> Dict[str, Any]:
    """Full integrity-checked scoring run.  Returns the scores manifest."""
    pre = verify_protocol(protocol_path)
    manifest = _load_json(protocol_path)
    providers = _load_providers(manifest)

    inference_path = manifest["dataset"]["files"]["inference"]["path"]
    rows = list(_iter_jsonl(inference_path))
    expected_rows = manifest["dataset"].get("rows")
    if expected_rows is not None and len(rows) != expected_rows:
        raise ScoringError(
            f"inference rows {len(rows)} != protocol-frozen {expected_rows}")

    records, counts = score_rows(rows, providers)

    os.makedirs(out_dir, exist_ok=True)
    forecasts_path = os.path.join(out_dir, "forecasts.jsonl")
    with open(forecasts_path, "w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, sort_keys=True, allow_nan=False) + "\n")

    post = verify_protocol(protocol_path)
    scores_manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": _utc_now(),
        "git_sha": reg.current_git_sha(),
        "protocol": {"path": protocol_path,
                     "sha256": pre["protocol_sha256"]},
        "verification": {"pre": pre, "post": post},
        "counts": counts,
        "outputs": {"forecasts": {"path": forecasts_path,
                                  "rows": len(records),
                                  "sha256": reg.sha256_file(forecasts_path)}},
    }
    manifest_path = os.path.join(out_dir, "scores_manifest.json")
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(scores_manifest, f, indent=2, sort_keys=True,
                  allow_nan=False)
        f.write("\n")
    return scores_manifest


def _load_json(path: str) -> Dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        raise ScoringError(f"unreadable JSON {path!r}: {e}") from e


def _iter_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    try:
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except ValueError as e:
                    raise ScoringError(
                        f"{path}:{i}: bad JSONL: {e}") from e
    except OSError as e:
        raise ScoringError(f"unreadable {path!r}: {e}") from e


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args(argv)
    try:
        sm = run_scoring(args.protocol, args.out_dir)
    except (ProtocolError, ScoringError, ForecastUnavailable) as e:
        print(json.dumps({"status": "failed", "error": str(e)}, indent=2))
        return 1
    print(json.dumps({"status": "ok",
                      "counts": sm["counts"],
                      "outputs": sm["outputs"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
