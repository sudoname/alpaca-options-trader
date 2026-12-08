"""Pre-registered entry cost gate (see COST_GATE_EXPERIMENT.md).

Pure decision logic: no broker access, no I/O, no imports from the trading
stack. ``evaluate_entry_cost_gate`` inspects the freshest entry quote and
returns ``None`` (pass) or a short reason token (block). With the flag OFF
(the default) it always passes, so the live entry path is unchanged.

Thresholds were registered from decision-time quote eligibility only —
outcomes were never consulted (COST_GATE_EXPERIMENT.md §2).
"""

from dataclasses import dataclass
from typing import Mapping, Optional

GATE_PREFIX = "cost_gate"


@dataclass(frozen=True)
class CostGateConfig:
    """Registered defaults; env names in comments (COST_GATE_EXPERIMENT.md §3)."""

    enabled: bool = False              # ENTRY_COST_GATE
    max_abs_spread: float = 0.10       # COST_GATE_MAX_ABS_SPREAD ($/share)
    max_rel_spread_pct: float = 3.0    # COST_GATE_MAX_REL_SPREAD_PCT (% of mid)
    min_top_size: int = 1              # COST_GATE_MIN_TOP_SIZE (contracts, 0 = off)
    require_size_data: bool = False    # COST_GATE_REQUIRE_SIZE_DATA (fail-closed)


def _pos_float(value) -> Optional[float]:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if f > 0 else None


def _size(value) -> Optional[int]:
    try:
        n = int(float(value))
    except (TypeError, ValueError):
        return None
    return n if n >= 0 else None


def evaluate_entry_cost_gate(quote: Optional[Mapping],
                             cfg: CostGateConfig) -> Optional[str]:
    """Return None to allow the entry, or a reason token to block it.

    Fail-closed on a missing/one-sided/crossed quote when enabled: the
    crossing cost cannot be bounded without a valid two-sided market.
    The size tier fails OPEN on missing size data unless
    ``require_size_data`` is set (historical feeds omitted sizes).
    """
    if not cfg.enabled:
        return None
    bid = _pos_float((quote or {}).get("bid"))
    ask = _pos_float((quote or {}).get("ask"))
    if bid is None or ask is None or ask < bid:
        return "no_two_sided_quote"

    spread = ask - bid
    if spread > cfg.max_abs_spread + 1e-9:
        return f"abs_spread:{spread:.2f}>{cfg.max_abs_spread:.2f}"

    rel_pct = spread / ((ask + bid) / 2.0) * 100.0
    if rel_pct > cfg.max_rel_spread_pct + 1e-9:
        return f"rel_spread:{rel_pct:.1f}%>{cfg.max_rel_spread_pct:.1f}%"

    if cfg.min_top_size > 0:
        bid_size = _size(quote.get("bid_size"))
        ask_size = _size(quote.get("ask_size"))
        if bid_size is None or ask_size is None:
            if cfg.require_size_data:
                return "missing_size_data"
        elif bid_size < cfg.min_top_size or ask_size < cfg.min_top_size:
            return f"thin_top:{bid_size}x{ask_size}<{cfg.min_top_size}"

    return None
