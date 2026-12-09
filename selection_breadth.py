"""Pre-registered selection-breadth constraint (SELECTION_BREADTH_EXPERIMENT.md).

Pure decision logic: no broker access, no I/O, no imports from the trading
stack. ``evaluate_selection_breadth`` inspects the candidate's symbol/side
against the trailing recorded entry stream and returns ``None`` (pass) or a
short reason token (block). With the flag OFF (the default) it always
passes, so the live ranking/entry path is unchanged.

Thresholds were registered from the decision-time candidate stream only —
outcomes were never consulted (SELECTION_BREADTH_EXPERIMENT.md §2).
"""

import re
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Iterable, Mapping, Optional, Sequence

BREADTH_PREFIX = "breadth"

# Recorded entry days are date.isoformat() strings. See _entry_day.
_ISO_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")


@dataclass(frozen=True)
class BreadthConfig:
    """Registered defaults; env names in comments (§3 of the prereg doc)."""

    enabled: bool = False            # SELECTION_BREADTH
    window_days: int = 7             # BREADTH_WINDOW_DAYS (calendar)
    max_per_symbol: int = 2          # BREADTH_MAX_PER_SYMBOL (entries/window)
    max_side_fraction: float = 0.75  # BREADTH_MAX_SIDE_FRACTION
    side_min_sample: int = 10        # BREADTH_SIDE_MIN_SAMPLE (0 = tier off)


def _entry_day(entry: Mapping) -> Optional[date]:
    raw = entry.get("day")
    if isinstance(raw, date):
        return raw
    # Strict YYYY-MM-DD only. Python >= 3.11 fromisoformat() also accepts
    # compact ("20261208") and week-date forms, which would make this
    # documented-deterministic gate depend on the interpreter version for
    # malformed rows (ints, etc.). Recorded days are always isoformat().
    if not isinstance(raw, str) or not _ISO_DAY.fullmatch(raw):
        return None
    try:
        return date.fromisoformat(raw)
    except ValueError:
        return None


def entries_in_window(entries: Iterable[Mapping], today: date,
                      window_days: int) -> list:
    """Entries whose day falls inside (today - window_days, today].

    Un-parseable or future-dated rows are dropped (they cannot be placed in
    the window, and counting them would make the gate non-deterministic).
    """
    lo = today - timedelta(days=window_days)
    kept = []
    for e in entries or ():
        d = _entry_day(e)
        if d is not None and lo < d <= today:
            kept.append(e)
    return kept


def evaluate_selection_breadth(symbol: str, side: str, today: date,
                               recent_entries: Sequence[Mapping],
                               cfg: BreadthConfig) -> Optional[str]:
    """Return None to allow the entry, or a reason token to block it.

    ``recent_entries`` is the recorded entry stream (dicts with ``day``,
    ``symbol``, ``side``); the caller is responsible for persistence. Both
    tiers count the candidate AS IF entered, so the check is prospective:

    - symbol cap: entries for this symbol in the window must stay
      < ``max_per_symbol`` BEFORE adding this one (i.e. the cap is the
      maximum reachable count);
    - side balance: once the window holds >= ``side_min_sample`` entries,
      (same-side + 1) / (total + 1) must not exceed ``max_side_fraction``.
    """
    if not cfg.enabled:
        return None
    window = entries_in_window(recent_entries, today, cfg.window_days)

    if cfg.max_per_symbol > 0:
        n_sym = sum(1 for e in window if e.get("symbol") == symbol)
        if n_sym >= cfg.max_per_symbol:
            return (f"symbol_cap:{symbol}:{n_sym}>="
                    f"{cfg.max_per_symbol}/{cfg.window_days}d")

    if cfg.side_min_sample > 0 and len(window) >= cfg.side_min_sample:
        same = sum(1 for e in window if e.get("side") == side)
        frac = (same + 1) / (len(window) + 1)
        if frac > cfg.max_side_fraction + 1e-9:
            return (f"side_balance:{side}:{frac:.2f}>"
                    f"{cfg.max_side_fraction:.2f}")

    return None
