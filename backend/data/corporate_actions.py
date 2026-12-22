"""Corporate action (bonus, split, consolidation) detection, backward OHLCV adjustment, and repair CLI."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .storage import MarketDataStore

__all__ = [
    "ALLOWED_CA_EQUITY_SERIES",
    "CorporateAction",
    "ParsedActionSpec",
    "detect_actions_from_yfinance_overlap",
    "detect_fallback_actions_from_daily_gap",
    "detect_yahoo_year_boundary_cliffs",
    "fetch_yfinance_splits",
    "match_yfinance_split",
    "parse_manual_action_spec",
    "parse_nse_corporate_action_subject",
    "parse_nse_corporate_actions_payload",
    "repair_store_corporate_actions",
    "scan_store_corporate_actions",
]

logger = logging.getLogger(__name__)

ALLOWED_CA_EQUITY_SERIES: frozenset[str] = frozenset({"EQ", "BE", "BZ", "SM"})

# Non-equity / non-share-count-multiplying terms that MUST NEVER trigger split/bonus adjustment.
_EXCLUDED_CLAUSE_RE = re.compile(
    r"\b(?:"
    r"ncrps|ncd|debentures?|preference|pref\.?\s+shares?|ccps|ocrps|rps|"
    r"warrants?|bonds?|scheme\s+of\s+arrangement|demerger|spin[\s-]?off|"
    r"buy[\s-]?back|rights|capital\s+reduction|distribution|per\s+unit|"
    r"redemption|interest\s+payment"
    r")\b",
    re.IGNORECASE,
)

# Split clauses on "/" or ";" while keeping "/-" intact (e.g. "Rs 10/-" or "Rs 5 /-").
_CLAUSE_SPLIT_RE = re.compile(r"(?<!-)\s*/\s*(?!-)|;")

# Equity bonus ratio: NSE convention "Bonus A:B" => A new bonus shares for every B existing shares.
_BONUS_RATIO_RE = re.compile(
    r"\bbonus(?:\s+issue)?\s+(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)

# Face value change shared across splits ("Rs10/- ... To Re 1/-", "Rs 5 /- ... To Re 1/-")
# and consolidations ("From Re 1 Per Share To Rs 10 Per Share").
_FV_CHANGE_RE = re.compile(
    r"\bfrom\s+(?:rs\.?|re\.?|inr)?\s*(\d+(?:\.\d+)?)\s*(?:/-)?\s*"
    r"(?:per\s+share\s+)?to\s+(?:rs\.?|re\.?|inr)?\s*(\d+(?:\.\d+)?)\s*(?:/-)?",
    re.IGNORECASE,
)

_SPLIT_KEYWORD_RE = re.compile(r"\b(?:split|sub[\s-]?division)\b", re.IGNORECASE)
_CONSOLIDATION_KEYWORD_RE = re.compile(r"\b(?:consolidation|reverse\s+split)\b", re.IGNORECASE)


@dataclass(frozen=True)
class ParsedActionSpec:
    """Normalized equity split, bonus, or consolidation ratio parsed from an NSE subject."""

    action_type: str  # "bonus" | "split" | "consolidation" | "split+bonus"
    price_factor: float
    volume_factor: float
    detail: str


@dataclass(frozen=True)
class CorporateAction:
    """Canonical corporate action event for backward OHLCV and fundamentals adjustment."""

    symbol: str
    ex_date: str  # ISO YYYY-MM-DD (official action ex-date)
    action_type: str  # "bonus" | "split" | "consolidation" | "split+bonus" | "split_or_bonus" | "manual"
    price_factor: float
    volume_factor: float
    cutoff_date: str | None = None  # ISO YYYY-MM-DD; defaults to ex_date (or YYYY-01-01 for Yahoo boundary)
    raw_ratio: float | None = None
    prev_close_before: float | None = None
    ex_open_after: float | None = None
    bhavcopy_prev_close: float | None = None
    source: str = "nse_corp_action"
    new_isin: str | None = None
    notes: str = ""

    @property
    def effective_cutoff_date(self) -> str:
        return self.cutoff_date or self.ex_date

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "ex_date": self.ex_date,
            "cutoff_date": self.effective_cutoff_date,
            "action_type": self.action_type,
            "price_factor": round(float(self.price_factor), 8),
            "volume_factor": round(float(self.volume_factor), 8),
            "source": self.source,
            "notes": self.notes,
        }


def _combine_action_types(types: set[str]) -> str:
    cleaned = {t.strip().lower() for t in types if t and t.strip()}
    if not cleaned:
        return "split_or_bonus"
    if len(cleaned) == 1:
        return next(iter(cleaned))
    if cleaned == {"bonus", "split"}:
        return "split+bonus"
    return "+".join(sorted(cleaned))


def _parse_nse_ex_date(raw: Any) -> date | None:
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    text = str(raw).strip()
    if not text:
        return None
    for fmt in ("%d-%b-%Y", "%Y-%m-%d", "%d-%m-%Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def parse_nse_corporate_action_subject(subject: str | None) -> ParsedActionSpec | None:
    """Parse an NSE Corporate Actions `subject` string into an equity adjustment factor.

    Handles all observed NSE 2023-2026 equity Bonus (`Bonus A:B`), Face Value Split
    (`From Rs10/- ... To Re 1/-`, `From Rs 5 /- ... To Re 1/-`), Consolidation
    (`From Re 1 Per Share To Rs 10 Per Share`), and compound subjects while strictly
    excluding Bonus NCRPS/Debentures/Preference shares, Demergers, Rights, Buybacks,
    and pure Dividends.
    """
    if not subject:
        return None
    cleaned = " ".join(str(subject).strip().split())
    if not cleaned:
        return None

    clauses = [part.strip() for part in _CLAUSE_SPLIT_RE.split(cleaned) if part.strip()]
    matched_types: set[str] = set()
    matched_details: list[str] = []
    combined_price_factor = 1.0

    for clause in clauses:
        if _EXCLUDED_CLAUSE_RE.search(clause):
            continue

        # 1. Equity Bonus (A:B => A bonus shares per B existing => factor = B / (A + B))
        bonus_match = _BONUS_RATIO_RE.search(clause)
        if bonus_match:
            a = float(bonus_match.group(1))
            b = float(bonus_match.group(2))
            if a > 0.0 and b > 0.0:
                pf = b / (a + b)
                combined_price_factor *= pf
                matched_types.add("bonus")
                matched_details.append(f"Bonus {bonus_match.group(1)}:{bonus_match.group(2)}")

        # 2. Face Value Split / Sub-Division (From old_fv To new_fv where new_fv < old_fv)
        if _SPLIT_KEYWORD_RE.search(clause):
            fv_match = _FV_CHANGE_RE.search(clause)
            if fv_match:
                old_fv = float(fv_match.group(1))
                new_fv = float(fv_match.group(2))
                if old_fv > 0.0 and new_fv > 0.0 and new_fv < old_fv:
                    pf = new_fv / old_fv
                    combined_price_factor *= pf
                    matched_types.add("split")
                    matched_details.append(f"Split {fv_match.group(1)}->{fv_match.group(2)}")

        # 3. Consolidation / Reverse Split (From old_fv To new_fv where new_fv > old_fv)
        if _CONSOLIDATION_KEYWORD_RE.search(clause):
            fv_match = _FV_CHANGE_RE.search(clause)
            if fv_match:
                old_fv = float(fv_match.group(1))
                new_fv = float(fv_match.group(2))
                if old_fv > 0.0 and new_fv > 0.0 and new_fv > old_fv:
                    pf = new_fv / old_fv
                    combined_price_factor *= pf
                    matched_types.add("consolidation")
                    matched_details.append(f"Consolidation {fv_match.group(1)}->{fv_match.group(2)}")

    if not matched_types or not math.isfinite(combined_price_factor) or combined_price_factor <= 0.0:
        return None
    if abs(combined_price_factor - 1.0) <= 1e-6:
        return None

    return ParsedActionSpec(
        action_type=_combine_action_types(matched_types),
        price_factor=combined_price_factor,
        volume_factor=1.0 / combined_price_factor,
        detail="; ".join(matched_details),
    )


def parse_nse_corporate_actions_payload(
    entries: Iterable[Mapping[str, Any]] | None,
    *,
    symbols_filter: set[str] | None = None,
    from_date: date | None = None,
    to_date: date | None = None,
    source: str = "nse_corp_action",
) -> list[CorporateAction]:
    """Parse raw NSE `/api/corporates-corporateActions` JSON rows into grouped `CorporateAction`s.

    NSE emits separate JSON rows when an equity has both a Face Value Split and a Bonus on
    the same `exDate` (e.g. BAJFINANCE on 16-Jun-2025). This function groups by `(symbol, ex_date)`
    and multiplies `price_factor` / `volume_factor` so each `(symbol, ex_date)` yields one
    exact combined adjustment.
    """
    from .storage import normalize_symbol

    if not entries:
        return []

    norm_filter = {normalize_symbol(s) for s in symbols_filter} if symbols_filter is not None else None
    grouped: dict[tuple[str, date], dict[str, Any]] = {}

    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        series = str(entry.get("series") or "").strip().upper()
        if series and series not in ALLOWED_CA_EQUITY_SERIES:
            continue

        raw_sym = str(entry.get("symbol") or "").strip()
        if not raw_sym:
            continue
        sym = normalize_symbol(raw_sym)
        if norm_filter is not None and sym not in norm_filter:
            continue

        ex_dt = _parse_nse_ex_date(entry.get("exDate"))
        if ex_dt is None:
            continue
        if from_date is not None and ex_dt < from_date:
            continue
        if to_date is not None and ex_dt > to_date:
            continue

        raw_subject = str(entry.get("subject") or "").strip()
        parsed = parse_nse_corporate_action_subject(raw_subject)
        if parsed is None:
            continue

        # Note: NSE CA API frequently returns stale/historical ISINs (e.g. pre-split
        # ISINs for TRENT/CONCOR); authoritative ISIN updates must come only from live
        # Bhavcopy rows, never from NSE CA `entry["isin"]`.
        key = (sym, ex_dt)
        bucket = grouped.get(key)
        if bucket is None:
            grouped[key] = {
                "types": {parsed.action_type},
                "price_factor": parsed.price_factor,
                "volume_factor": parsed.volume_factor,
                "subjects": [raw_subject],
            }
        else:
            # Avoid double-counting exact duplicate JSON rows for the same subject.
            if raw_subject in bucket["subjects"]:
                continue
            bucket["types"].add(parsed.action_type)
            bucket["price_factor"] *= parsed.price_factor
            bucket["volume_factor"] *= parsed.volume_factor
            bucket["subjects"].append(raw_subject)

    actions: list[CorporateAction] = []
    for (sym, ex_dt), bucket in sorted(grouped.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        pf = float(bucket["price_factor"])
        vf = float(bucket["volume_factor"])
        if not math.isfinite(pf) or pf <= 0.0 or abs(pf - 1.0) <= 1e-6:
            continue
        # Flatten composite types (e.g. {"split+bonus", "bonus"} -> "split+bonus")
        flat_types: set[str] = set()
        for t in bucket["types"]:
            flat_types.update(part for part in t.split("+") if part)
        actions.append(
            CorporateAction(
                symbol=sym,
                ex_date=ex_dt.isoformat(),
                cutoff_date=ex_dt.isoformat(),
                action_type=_combine_action_types(flat_types),
                price_factor=pf,
                volume_factor=vf,
                source=source,
                new_isin=None,
                notes="; ".join(bucket["subjects"]),
            )
        )
    return actions


def fetch_yfinance_splits(yf_ticker: str) -> dict[date, float]:
    """Fetch split/bonus multipliers from Yahoo Finance (`Ticker.splits`).

    Returns `{ex_date: split_ratio}` where `split_ratio = 2.0` denotes 2 post-split
    shares per 1 pre-split share (`price_factor = 1.0 / split_ratio = 0.5`).
    """
    try:
        import yfinance as yf
    except ImportError:
        return {}

    try:
        series = yf.Ticker(yf_ticker).splits
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError) as exc:
        logger.debug("yfinance splits fetch failed for %s: %s", yf_ticker, exc)
        return {}

    if series is None or len(series) == 0:
        return {}

    result: dict[date, float] = {}
    for ts, val in series.items():
        try:
            ratio = float(val)
            dt = pd.Timestamp(ts).date()
        except (TypeError, ValueError):
            continue
        if not math.isfinite(ratio) or ratio <= 0.0 or abs(ratio - 1.0) <= 1e-6:
            continue
        result[dt] = ratio
    return result


def match_yfinance_split(
    splits: Mapping[date, float],
    target_date: date,
    *,
    max_day_diff: int = 3,
) -> tuple[date, float] | None:
    """Return `(split_date, split_ratio)` closest to `target_date` within `±max_day_diff` days."""
    best: tuple[int, date, float] | None = None
    for split_dt, ratio in splits.items():
        if not math.isfinite(ratio) or ratio <= 0.0 or abs(ratio - 1.0) <= 1e-6:
            continue
        diff = abs((split_dt - target_date).days)
        if diff <= max_day_diff and (best is None or diff < best[0]):
            best = (diff, split_dt, float(ratio))
    if best is None:
        return None
    return best[1], best[2]


def _price_closer_to_adjusted(
    observed_after: float,
    prev_before: float,
    price_factor: float,
    *,
    margin: float = 0.0,
) -> bool:
    """Return True if `observed_after` is strictly closer in log-space to adjusted price."""
    if observed_after <= 0.0 or prev_before <= 0.0 or price_factor <= 0.0:
        return False
    dist_adj = abs(math.log(observed_after / (prev_before * price_factor)))
    dist_unadj = abs(math.log(observed_after / prev_before))
    return (dist_adj + margin) < dist_unadj


def detect_fallback_actions_from_daily_gap(
    incoming_df: pd.DataFrame,
    store: MarketDataStore,
    *,
    symbols_with_nse_ca: set[tuple[str, str]] | None = None,
    yf_splits_fetcher: Callable[[str], Mapping[date, float]] | None = None,
) -> list[CorporateAction]:
    """Secondary fallback trigger when NSE CA API is unavailable or missed a symbol.

    Flags equity rows exhibiting either an ISIN change (face-value splits) or a large
    sustained open+close gap (`o2pc` and `c2c` both <= 0.78 or both >= 1.35 — excluding
    intraday crashes like POLICYBZR/IEX/INDUSINDBK where `o2pc >= 0.85`). Every candidate
    MUST be positively confirmed by `yfinance` `.splits` before returning an action.
    """
    from .storage import normalize_symbol

    if incoming_df is None or incoming_df.empty:
        return []

    seen_ca = set(symbols_with_nse_ca or ())
    splits_fn = yf_splits_fetcher or fetch_yfinance_splits
    splits_cache: dict[str, Mapping[date, float]] = {}

    work = incoming_df.copy()
    work["symbol"] = work["symbol"].astype(str).map(normalize_symbol)
    work["timestamp"] = pd.to_datetime(work["timestamp"]).dt.normalize()
    work = work.sort_values(["timestamp", "symbol"]).reset_index(drop=True)

    has_isin_col = "isin" in work.columns
    has_prev_close_col = "prev_close" in work.columns
    actions: list[CorporateAction] = []
    # Track latest close & date seen chronologically per symbol across multi-day backfills
    latest_close_by_sym: dict[str, tuple[date, float]] = {}

    for row in work.itertuples(index=False):
        sym = str(row.symbol)
        info = store.get_symbol_info(sym)
        if info is not None and info.asset_type == "index":
            continue

        bar_date = pd.Timestamp(row.timestamp).date()
        bar_date_iso = bar_date.isoformat()
        bar_open = float(row.open)
        bar_close = float(row.close)
        bar_isin = str(getattr(row, "isin", "") or "").strip().upper() if has_isin_col else ""
        raw_bhav_prev = getattr(row, "prev_close", None) if has_prev_close_col else None
        try:
            bhav_prev_c = float(raw_bhav_prev) if raw_bhav_prev is not None else None
            if bhav_prev_c is not None and (not math.isfinite(bhav_prev_c) or bhav_prev_c <= 0.0):
                bhav_prev_c = None
        except (TypeError, ValueError):
            bhav_prev_c = None

        if (sym, bar_date_iso) in seen_ca or store.has_corporate_action(sym, bar_date_iso):
            latest_close_by_sym[sym] = (bar_date, bar_close)
            continue

        # Resolve immediately preceding trading bar strictly < bar_date
        prev_info = latest_close_by_sym.get(sym)
        prev_date: date | None = None
        prev_close: float | None = None
        if prev_info is not None and prev_info[0] < bar_date:
            prev_date, prev_close = prev_info
        else:
            df_existing = store.get_ohlcv(sym, "1D", fetch_if_missing=False)
            if not df_existing.empty:
                prior = df_existing[df_existing["timestamp"] < pd.Timestamp(bar_date)]
                if not prior.empty:
                    prev_date = pd.Timestamp(prior["timestamp"].iloc[-1]).date()
                    prev_close = float(prior["close"].iloc[-1])

        latest_close_by_sym[sym] = (bar_date, bar_close)

        if prev_close is None or prev_close <= 0.0 or prev_date is None:
            continue

        stored_isin = (info.isin or "").strip().upper() if info is not None else ""
        isin_changed = bool(bar_isin and stored_isin and bar_isin != stored_isin)

        o2pc = bar_open / prev_close
        c2c = bar_close / prev_close
        sustained_drop = o2pc <= 0.78 and c2c <= 0.78
        sustained_jump = o2pc >= 1.35 and c2c >= 1.35

        if not (isin_changed or sustained_drop or sustained_jump):
            continue

        yf_ticker = info.yf_ticker if (info and info.yf_ticker) else f"{sym}.NS"
        if yf_ticker not in splits_cache:
            splits_cache[yf_ticker] = splits_fn(yf_ticker)
        matched = match_yfinance_split(splits_cache[yf_ticker], bar_date, max_day_diff=3)
        if matched is None:
            logger.info(
                "Skipping unconfirmed %s gap on %s (o2pc=%.4f, c2c=%.4f, isin_changed=%s).",
                sym,
                bar_date_iso,
                o2pc,
                c2c,
                isin_changed,
            )
            continue

        split_dt, split_ratio = matched
        price_factor = 1.0 / split_ratio
        volume_factor = split_ratio
        if not _price_closer_to_adjusted(bar_open, prev_close, price_factor):
            continue

        action_type = "consolidation" if price_factor > 1.0 else "split_or_bonus"
        reason = "isin_change+yf_splits" if isin_changed else "gap+yf_splits"
        actions.append(
            CorporateAction(
                symbol=sym,
                ex_date=bar_date_iso,
                cutoff_date=bar_date_iso,
                action_type=action_type,
                price_factor=price_factor,
                volume_factor=volume_factor,
                raw_ratio=o2pc,
                prev_close_before=prev_close,
                ex_open_after=bar_open,
                bhavcopy_prev_close=bhav_prev_c,
                source="yfinance_splits",
                new_isin=bar_isin or None,
                notes=f"Confirmed via {reason} (yf split {split_ratio:g} on {split_dt.isoformat()})",
            )
        )
        seen_ca.add((sym, bar_date_iso))

    return actions


def detect_actions_from_yfinance_overlap(
    symbol: str,
    yf_ticker: str,
    incoming_df: pd.DataFrame,
    stored_df: pd.DataFrame,
    store: MarketDataStore,
    *,
    is_hourly: bool = False,
    yf_splits_fetcher: Callable[[str], Mapping[date, float]] | None = None,
) -> list[CorporateAction]:
    """Detect splits/bonuses when Yahoo Finance retroactively adjusts overlapping 1D or 1H bars."""
    from .storage import normalize_symbol

    if incoming_df is None or incoming_df.empty or stored_df is None or stored_df.empty:
        return []

    sym = normalize_symbol(symbol)
    info = store.get_symbol_info(sym)
    if info is not None and info.asset_type == "index":
        return []

    inc = incoming_df[["timestamp", "close"]].copy()
    prev = stored_df[["timestamp", "close"]].copy()
    if is_hourly:
        inc["_key"] = pd.to_datetime(inc["timestamp"])
        prev["_key"] = pd.to_datetime(prev["timestamp"])
    else:
        inc["_key"] = pd.to_datetime(inc["timestamp"]).dt.normalize()
        prev["_key"] = pd.to_datetime(prev["timestamp"]).dt.normalize()

    merged = prev.merge(inc, on="_key", suffixes=("_prev", "_inc"))
    if merged.empty:
        return []

    ratios = merged["close_inc"].to_numpy(dtype=float) / merged["close_prev"].to_numpy(dtype=float)
    valid = np.isfinite(ratios) & (ratios > 0.0)
    if not np.any(valid):
        return []

    min_deviating = 2 if is_hourly else 1
    deviating = valid & ((ratios <= 0.92) | (ratios >= 1.15))
    if int(np.sum(deviating)) < min_deviating:
        return []

    splits_fn = yf_splits_fetcher or fetch_yfinance_splits
    splits = splits_fn(yf_ticker)
    if not splits:
        return []

    overlap_dates = pd.to_datetime(merged["_key"]).dt.date.to_numpy()
    earliest_overlap_date = pd.Timestamp(merged["_key"].min()).date()
    latest_incoming_date = pd.Timestamp(inc["_key"].max()).date()
    inc_ts_norm = pd.to_datetime(incoming_df["timestamp"]).dt.normalize()
    stored_ts_norm = pd.to_datetime(stored_df["timestamp"]).dt.normalize()

    # Find split(s) whose ex-date falls after the earliest overlap bar and whose factor
    # matches the median ratio of strictly PRE-ex-date overlapping bars (so delayed syncs
    # where >= 50% of overlap bars are post-ex-date never mask the split).
    candidates: list[CorporateAction] = []
    for split_dt, split_ratio in sorted(splits.items()):
        if split_dt <= earliest_overlap_date or split_dt > (latest_incoming_date + timedelta(days=3)):
            continue
        ex_iso = split_dt.isoformat()
        if store.has_corporate_action(sym, ex_iso):
            continue
        pre_mask = valid & (overlap_dates < split_dt)
        if int(np.sum(pre_mask)) < min_deviating:
            continue
        pre_median = float(np.median(ratios[pre_mask]))
        pf = 1.0 / split_ratio
        if abs(math.log(pre_median / pf)) > 0.08:
            continue

        split_ts = pd.Timestamp(split_dt)
        post_inc = incoming_df[inc_ts_norm >= split_ts]
        ex_open_after = float(post_inc["open"].iloc[0]) if not post_inc.empty else None
        pre_stored = stored_df[stored_ts_norm < split_ts]
        prev_close_before = float(pre_stored["close"].iloc[-1]) if not pre_stored.empty else None

        action_type = "consolidation" if pf > 1.0 else "split_or_bonus"
        candidates.append(
            CorporateAction(
                symbol=sym,
                ex_date=ex_iso,
                cutoff_date=ex_iso,
                action_type=action_type,
                price_factor=pf,
                volume_factor=split_ratio,
                raw_ratio=pre_median,
                prev_close_before=prev_close_before,
                ex_open_after=ex_open_after,
                source="yfinance_overlap",
                notes=(
                    f"Detected via {'1H' if is_hourly else '1D'} yfinance overlap "
                    f"(pre_median_ratio={pre_median:.4f}, yf_split={split_ratio:g})"
                ),
            )
        )
    return candidates


def detect_yahoo_year_boundary_cliffs(
    symbol: str,
    df_1d: pd.DataFrame,
    splits: Mapping[date, float],
    *,
    already_recorded_ex_dates: set[str] | None = None,
) -> list[CorporateAction]:
    """Detect Yahoo Finance's calendar-year boundary bug (e.g., TRENT 2026-01-01, CONCOR 2025-01-01).

    Yahoo Finance occasionally split-adjusts only the calendar year of an ex-bonus/ex-split
    date (`Jan 1 .. ex_date - 1`), leaving bars prior to `Jan 1` of that year unadjusted.
    This emits a `CorporateAction` with `ex_date=<real ex_date>` and `cutoff_date=<YYYY-01-01>`
    only when:
      1. `Jan 1` of `ex_date.year` has a cliff matching `price_factor` within ±6% open / ±8% close,
      2. The actual `ex_date` itself is already smooth (`ex_open` closer to `ex_prev_close` than scaled).
    """
    from .storage import normalize_symbol

    if df_1d is None or df_1d.empty or not splits:
        return []

    sym = normalize_symbol(symbol)
    recorded = already_recorded_ex_dates or set()
    ts_norm = pd.to_datetime(df_1d["timestamp"]).dt.normalize()
    actions: list[CorporateAction] = []

    for ex_dt, split_ratio in sorted(splits.items()):
        if not math.isfinite(split_ratio) or split_ratio <= 0.0 or abs(split_ratio - 1.0) <= 0.05:
            continue
        ex_iso = ex_dt.isoformat()
        if ex_iso in recorded:
            continue

        price_factor = 1.0 / float(split_ratio)
        volume_factor = float(split_ratio)

        # Ensure the real ex_date itself is already adjusted (smooth) before blaming Jan 1.
        ex_ts = pd.Timestamp(ex_dt)
        pre_ex = df_1d[ts_norm < ex_ts]
        post_ex = df_1d[ts_norm >= ex_ts]
        if pre_ex.empty or post_ex.empty:
            continue
        ex_prev_close = float(pre_ex["close"].iloc[-1])
        ex_open = float(post_ex["open"].iloc[0])
        if _price_closer_to_adjusted(ex_open, ex_prev_close, price_factor):
            # The cliff is still at ex_date itself — normal ex_date adjustment handles it.
            continue

        jan1 = date(ex_dt.year, 1, 1)
        if jan1 == ex_dt:
            continue
        jan1_ts = pd.Timestamp(jan1)
        pre_jan1 = df_1d[ts_norm < jan1_ts]
        post_jan1 = df_1d[ts_norm >= jan1_ts]
        if pre_jan1.empty or post_jan1.empty:
            continue

        prev_dt = pd.Timestamp(pre_jan1["timestamp"].iloc[-1]).date()
        first_dt = pd.Timestamp(post_jan1["timestamp"].iloc[0]).date()
        if (first_dt - prev_dt).days > 10:
            continue

        prev_close = float(pre_jan1["close"].iloc[-1])
        first_open = float(post_jan1["open"].iloc[0])
        first_close = float(post_jan1["close"].iloc[0])
        if prev_close <= 0.0 or first_open <= 0.0 or first_close <= 0.0:
            continue

        o2pc = first_open / prev_close
        c2c = first_close / prev_close
        open_err = abs((o2pc / price_factor) - 1.0)
        close_err = abs((c2c / price_factor) - 1.0)
        boundary_margin = min(0.05, 0.25 * abs(math.log(price_factor)))
        if (
            open_err <= 0.06
            and close_err <= 0.08
            and _price_closer_to_adjusted(
                first_open, prev_close, price_factor, margin=boundary_margin
            )
        ):
            action_type = "consolidation" if price_factor > 1.0 else "split_or_bonus"
            actions.append(
                CorporateAction(
                    symbol=sym,
                    ex_date=ex_iso,
                    cutoff_date=jan1.isoformat(),
                    action_type=action_type,
                    price_factor=price_factor,
                    volume_factor=volume_factor,
                    raw_ratio=o2pc,
                    prev_close_before=prev_close,
                    ex_open_after=first_open,
                    source="yahoo_year_boundary",
                    notes=(
                        f"Yahoo calendar-year boundary cliff on {jan1.isoformat()} "
                        f"from {ex_iso} split/bonus (ratio={split_ratio:g}, o2pc={o2pc:.4f})"
                    ),
                )
            )

    return actions


def _parse_factor_token(raw: str) -> float:
    cleaned = raw.strip()
    if "/" in cleaned:
        parts = cleaned.split("/")
        if len(parts) != 2:
            raise ValueError(f"Invalid rational factor {raw!r}; expected 'num/den' or float.")
        num = float(parts[0].strip())
        den = float(parts[1].strip())
        if den == 0.0:
            raise ValueError(f"Zero denominator in factor {raw!r}.")
        val = num / den
    else:
        val = float(cleaned)
    if not math.isfinite(val) or val <= 0.0 or abs(val - 1.0) <= 1e-6:
        raise ValueError(f"Invalid price_factor {raw!r}; must be finite, > 0, and != 1.")
    return val


def parse_manual_action_spec(spec: str) -> CorporateAction:
    """Parse `--manual SYMBOL:EX_DATE:PRICE_FACTOR[:ACTION_TYPE[:CUTOFF_DATE]]`.

    Supports both decimal (`0.5`) and exact rational (`2/3`, `4/5`) price factors.
    """
    from .storage import normalize_symbol

    parts = [p.strip() for p in spec.split(":")]
    if len(parts) < 3 or len(parts) > 5:
        raise ValueError(
            f"Invalid manual action spec {spec!r}. "
            "Expected SYMBOL:EX_DATE:PRICE_FACTOR[:ACTION_TYPE[:CUTOFF_DATE]]."
        )
    sym = normalize_symbol(parts[0])
    if not sym:
        raise ValueError(f"Empty symbol in manual spec {spec!r}.")
    ex_dt = _parse_nse_ex_date(parts[1])
    if ex_dt is None:
        raise ValueError(f"Invalid ex_date {parts[1]!r} in manual spec {spec!r}; use YYYY-MM-DD.")
    pf = _parse_factor_token(parts[2])
    action_type = (parts[3].lower() if len(parts) >= 4 and parts[3] else "manual")
    cutoff_dt = ex_dt
    if len(parts) == 5 and parts[4]:
        parsed_cutoff = _parse_nse_ex_date(parts[4])
        if parsed_cutoff is None:
            raise ValueError(
                f"Invalid cutoff_date {parts[4]!r} in manual spec {spec!r}; use YYYY-MM-DD."
            )
        cutoff_dt = parsed_cutoff

    return CorporateAction(
        symbol=sym,
        ex_date=ex_dt.isoformat(),
        cutoff_date=cutoff_dt.isoformat(),
        action_type=action_type,
        price_factor=pf,
        volume_factor=1.0 / pf,
        source="manual",
        notes=f"Manual override ({spec})",
    )


def _find_1d_discontinuities(
    df_1d: pd.DataFrame,
    *,
    since: date | None = None,
) -> list[dict[str, Any]]:
    if df_1d is None or len(df_1d) < 2:
        return []
    ts = pd.to_datetime(df_1d["timestamp"]).dt.normalize()
    opens = df_1d["open"].to_numpy(dtype=float)
    closes = df_1d["close"].to_numpy(dtype=float)
    hits: list[dict[str, Any]] = []

    for i in range(1, len(df_1d)):
        dt = pd.Timestamp(ts.iloc[i]).date()
        if since is not None and dt < since:
            continue
        prev_c = float(closes[i - 1])
        cur_o = float(opens[i])
        cur_c = float(closes[i])
        if prev_c <= 0.0 or cur_o <= 0.0 or cur_c <= 0.0:
            continue
        o2pc = cur_o / prev_c
        c2c = cur_c / prev_c
        prev_dt = pd.Timestamp(ts.iloc[i - 1]).date()
        is_year_boundary = prev_dt.year < dt.year
        # Catch standard gaps (>18% sustained open+close or >25% close-to-close) plus Jan 1 cliffs
        if (
            (o2pc <= 0.82 and c2c <= 0.82)
            or (o2pc >= 1.25 and c2c >= 1.25)
            or c2c <= 0.75
            or c2c >= 1.40
            or (is_year_boundary and (o2pc <= 0.93 or o2pc >= 1.08))
        ):
            hits.append(
                {
                    "date": dt.isoformat(),
                    "prev_date": prev_dt.isoformat(),
                    "prev_close": round(prev_c, 4),
                    "open": round(cur_o, 4),
                    "close": round(cur_c, 4),
                    "o2pc": round(o2pc, 4),
                    "c2c": round(c2c, 4),
                    "is_year_boundary": is_year_boundary,
                }
            )
    return hits


def _find_1d_1h_mismatches(df_1d: pd.DataFrame, df_1h: pd.DataFrame) -> list[dict[str, Any]]:
    """Detect split-level mismatches where 1H and 1D disagree by > 12% across multiple days."""
    if df_1d is None or df_1d.empty or df_1h is None or df_1h.empty:
        return []
    d1 = df_1d[["timestamp", "close"]].copy()
    d1["_day"] = pd.to_datetime(d1["timestamp"]).dt.normalize()
    h1 = df_1h[["timestamp", "close"]].copy()
    h1["_day"] = pd.to_datetime(h1["timestamp"]).dt.normalize()
    h_last = h1.groupby("_day", as_index=False).last()
    joined = d1.merge(h_last, on="_day", suffixes=("_1d", "_1h"))
    if joined.empty:
        return []
    ratios = joined["close_1h"].to_numpy(dtype=float) / joined["close_1d"].to_numpy(dtype=float)
    bad_mask = np.isfinite(ratios) & ((ratios <= 0.88) | (ratios >= 1.12))
    if int(np.sum(bad_mask)) < 2:
        return []
    bad_rows = joined.loc[bad_mask]
    return [
        {
            "first_date": pd.Timestamp(bad_rows["_day"].iloc[0]).strftime("%Y-%m-%d"),
            "last_date": pd.Timestamp(bad_rows["_day"].iloc[-1]).strftime("%Y-%m-%d"),
            "days_mismatched": len(bad_rows),
            "median_1h_over_1d": round(float(np.median(ratios[bad_mask])), 4),
        }
    ]


def scan_store_corporate_actions(
    store: MarketDataStore,
    *,
    symbols: list[str] | None = None,
    since: date | None = None,
    use_nse: bool = True,
    use_yfinance: bool = True,
    fetcher: Any | None = None,
    yf_splits_fetcher: Callable[[str], Mapping[date, float]] | None = None,
) -> dict[str, Any]:
    """Audit `ohlcv_1d.parquet` and `ohlcv_1h.parquet` for unadjusted corporate actions."""
    from .storage import normalize_symbol

    universe = store.get_universe()
    stock_infos = [item for item in universe if item.asset_type == "stock"]
    if symbols:
        target_set = {normalize_symbol(s) for s in symbols}
        stock_infos = [item for item in stock_infos if item.symbol in target_set]
    target_syms = {item.symbol for item in stock_infos}

    all_1d = store.get_all_ohlcv("1D", symbols=list(target_syms), min_bars=2)
    all_1h = store.get_all_ohlcv("1H", symbols=list(target_syms), min_bars=1)

    # Determine date span across scanned symbols
    min_dt: date | None = None
    max_dt: date | None = None
    for df in all_1d.values():
        s_dt = pd.Timestamp(df["timestamp"].iloc[0]).date()
        e_dt = pd.Timestamp(df["timestamp"].iloc[-1]).date()
        if min_dt is None or s_dt < min_dt:
            min_dt = s_dt
        if max_dt is None or e_dt > max_dt:
            max_dt = e_dt
    if since is not None and (min_dt is None or since > min_dt):
        scan_from = since
    else:
        scan_from = min_dt

    # 1. Fetch official NSE corporate actions over the scan range (best-effort)
    nse_actions: list[CorporateAction] = []
    nse_available = False
    if use_nse and scan_from is not None and max_dt is not None:
        from .bhavcopy import NSEBhavcopyFetcher

        owns_fetcher = fetcher is None
        active_fetcher = fetcher if fetcher is not None else NSEBhavcopyFetcher()
        try:
            raw_ca = active_fetcher.fetch_corporate_actions(scan_from, max_dt)
            if isinstance(raw_ca, list):
                nse_available = True
                nse_actions = parse_nse_corporate_actions_payload(
                    raw_ca,
                    symbols_filter=target_syms,
                    from_date=scan_from,
                    to_date=max_dt,
                )
        finally:
            if owns_fetcher and hasattr(active_fetcher, "close"):
                active_fetcher.close()

    nse_by_sym: dict[str, list[CorporateAction]] = {}
    for act in nse_actions:
        nse_by_sym.setdefault(act.symbol, []).append(act)

    # 2. Scan every symbol for 1D discontinuities, Yahoo year-boundary cliffs, and 1D-vs-1H drift
    confirmed_repairs: list[CorporateAction] = []
    already_recorded: list[dict[str, Any]] = []
    unconfirmed_discontinuities: list[dict[str, Any]] = []
    mismatches_1d_1h: list[dict[str, Any]] = []
    confirmed_keys: set[tuple[str, str]] = set()
    splits_fn = yf_splits_fetcher or fetch_yfinance_splits

    for info in stock_infos:
        sym = info.symbol
        df_1d = all_1d.get(sym)
        if df_1d is None or len(df_1d) < 2:
            continue

        df_1h = all_1h.get(sym)
        if df_1h is not None and not df_1h.empty:
            for mm in _find_1d_1h_mismatches(df_1d, df_1h):
                mismatches_1d_1h.append({"symbol": sym, **mm})

        existing_sym_actions = store.get_corporate_actions(sym)
        recorded_ex_dates = {str(r["ex_date"]) for r in existing_sym_actions}
        already_recorded.extend(existing_sym_actions)

        ts_norm = pd.to_datetime(df_1d["timestamp"]).dt.normalize()
        sym_nse = nse_by_sym.get(sym, [])
        # Build combined splits map `{ex_date: volume_factor}` from NSE CA for Jan-1 check
        known_splits_map: dict[date, float] = {
            date.fromisoformat(a.ex_date): float(a.volume_factor) for a in sym_nse
        }

        # Check every official NSE corporate action against 1D continuity & 1H scale
        for act in sym_nse:
            if act.ex_date in recorded_ex_dates:
                continue
            ex_ts = pd.Timestamp(act.ex_date)
            pre = df_1d[ts_norm < ex_ts]
            post = df_1d[ts_norm >= ex_ts]
            if pre.empty or post.empty:
                continue
            prev_c = float(pre["close"].iloc[-1])
            ex_o = float(post["open"].iloc[0])
            needs_1d = _price_closer_to_adjusted(ex_o, prev_c, act.price_factor)
            needs_1h = False
            if not needs_1d and df_1h is not None and not df_1h.empty:
                pre_1h = df_1h[df_1h["timestamp"] < ex_ts]
                if not pre_1h.empty:
                    last_1h_ts = pd.Timestamp(pre_1h["timestamp"].iloc[-1]).normalize()
                    same_day_1d = df_1d[ts_norm == last_1h_ts]
                    if not same_day_1d.empty:
                        post_1d_c = float(same_day_1d["close"].iloc[-1])
                        last_1h_c = float(pre_1h["close"].iloc[-1])
                        unadj_1d_c = post_1d_c / act.price_factor
                        needs_1h = abs(math.log(last_1h_c / unadj_1d_c)) < abs(
                            math.log(last_1h_c / post_1d_c)
                        )
            if needs_1d or needs_1h:
                enriched = CorporateAction(
                    symbol=act.symbol,
                    ex_date=act.ex_date,
                    cutoff_date=act.ex_date,
                    action_type=act.action_type,
                    price_factor=act.price_factor,
                    volume_factor=act.volume_factor,
                    raw_ratio=round(ex_o / prev_c, 6) if prev_c > 0 else None,
                    prev_close_before=prev_c,
                    ex_open_after=ex_o,
                    source=act.source,
                    new_isin=None,
                    notes=act.notes,
                )
                confirmed_repairs.append(enriched)
                confirmed_keys.add((sym, act.ex_date))

        # Check Yahoo calendar-year boundary cliffs for known NSE splits
        boundary_hits = detect_yahoo_year_boundary_cliffs(
            sym,
            df_1d,
            known_splits_map,
            already_recorded_ex_dates=recorded_ex_dates | {k[1] for k in confirmed_keys if k[0] == sym},
        )
        for hit in boundary_hits:
            # Preserve exact NSE action_type & notes when available
            matching_nse = next((a for a in sym_nse if a.ex_date == hit.ex_date), None)
            if matching_nse is not None:
                hit = CorporateAction(
                    symbol=hit.symbol,
                    ex_date=hit.ex_date,
                    cutoff_date=hit.cutoff_date,
                    action_type=matching_nse.action_type,
                    price_factor=matching_nse.price_factor,
                    volume_factor=matching_nse.volume_factor,
                    raw_ratio=hit.raw_ratio,
                    prev_close_before=hit.prev_close_before,
                    ex_open_after=hit.ex_open_after,
                    source="yahoo_year_boundary",
                    new_isin=None,
                    notes=f"{matching_nse.notes} ({hit.notes})",
                )
            confirmed_repairs.append(hit)
            confirmed_keys.add((sym, hit.ex_date))

        # Scan raw 1D discontinuities to catch anything missed by NSE CA (or when offline/403)
        raw_hits = _find_1d_discontinuities(df_1d, since=since)
        if not raw_hits:
            continue

        covered_cutoffs = {
            a.effective_cutoff_date for a in confirmed_repairs if a.symbol == sym
        } | {str(r["cutoff_date"]) for r in existing_sym_actions}
        uncovered_hits = [h for h in raw_hits if h["date"] not in covered_cutoffs]
        if not uncovered_hits:
            continue

        yf_splits: Mapping[date, float] = {}
        if use_yfinance:
            yf_ticker = info.yf_ticker or f"{sym}.NS"
            yf_splits = splits_fn(yf_ticker)

        if yf_splits:
            # Check Jan-1 cliffs via yfinance splits too (in case NSE CA was unavailable)
            yf_boundary = detect_yahoo_year_boundary_cliffs(
                sym,
                df_1d,
                yf_splits,
                already_recorded_ex_dates=recorded_ex_dates
                | {k[1] for k in confirmed_keys if k[0] == sym},
            )
            for hit in yf_boundary:
                confirmed_repairs.append(hit)
                confirmed_keys.add((sym, hit.ex_date))
                covered_cutoffs.add(hit.effective_cutoff_date)

        for hit in uncovered_hits:
            if hit["date"] in covered_cutoffs:
                continue
            hit_dt = date.fromisoformat(hit["date"])
            matched = match_yfinance_split(yf_splits, hit_dt, max_day_diff=3) if yf_splits else None
            if matched is not None:
                split_dt, split_ratio = matched
                pf = 1.0 / split_ratio
                if (
                    split_dt.isoformat() not in recorded_ex_dates
                    and (sym, split_dt.isoformat()) not in confirmed_keys
                    and _price_closer_to_adjusted(hit["open"], hit["prev_close"], pf)
                ):
                    confirmed_repairs.append(
                        CorporateAction(
                            symbol=sym,
                            ex_date=split_dt.isoformat(),
                            cutoff_date=hit["date"],
                            action_type="consolidation" if pf > 1.0 else "split_or_bonus",
                            price_factor=pf,
                            volume_factor=split_ratio,
                            raw_ratio=hit["o2pc"],
                            prev_close_before=hit["prev_close"],
                            ex_open_after=hit["open"],
                            source="yfinance_splits",
                            notes=f"Confirmed via yfinance splits ({split_ratio:g} on {split_dt.isoformat()})",
                        )
                    )
                    confirmed_keys.add((sym, split_dt.isoformat()))
                    continue

            unconfirmed_discontinuities.append({"symbol": sym, **hit})

    confirmed_repairs.sort(key=lambda a: (a.effective_cutoff_date, a.ex_date, a.symbol))
    return {
        "symbols_scanned": len(stock_infos),
        "nse_ca_available": nse_available,
        "nse_ca_events_parsed": len(nse_actions),
        "confirmed_repairs": confirmed_repairs,
        "already_recorded_count": len(already_recorded),
        "unconfirmed_discontinuities": unconfirmed_discontinuities,
        "mismatches_1d_1h": mismatches_1d_1h,
    }


def repair_store_corporate_actions(
    store: MarketDataStore,
    *,
    symbols: list[str] | None = None,
    since: date | None = None,
    apply: bool = False,
    use_nse: bool = True,
    use_yfinance: bool = True,
    manual_specs: list[str] | None = None,
    refresh_fundamentals: bool = False,
    force: bool = False,
    fetcher: Any | None = None,
    yf_splits_fetcher: Callable[[str], Mapping[date, float]] | None = None,
) -> dict[str, Any]:
    """Preview (dry-run) or apply confirmed and/or manual corporate-action repairs."""
    actions_to_apply: list[CorporateAction] = []
    scan_report: dict[str, Any] | None = None

    if manual_specs:
        for spec in manual_specs:
            actions_to_apply.append(parse_manual_action_spec(spec))

    if not manual_specs:
        scan_report = scan_store_corporate_actions(
            store=store,
            symbols=symbols,
            since=since,
            use_nse=use_nse,
            use_yfinance=use_yfinance,
            fetcher=fetcher,
            yf_splits_fetcher=yf_splits_fetcher,
        )
        actions_to_apply.extend(scan_report["confirmed_repairs"])

    # Deduplicate by (symbol, ex_date), preserving explicit manual entries first
    deduped: list[CorporateAction] = []
    seen: set[tuple[str, str]] = set()
    for act in actions_to_apply:
        key = (act.symbol, act.ex_date)
        if key not in seen:
            seen.add(key)
            deduped.append(act)

    if not apply:
        return {
            "mode": "dry_run",
            "planned_actions": [a.to_summary_dict() for a in deduped],
            "planned_count": len(deduped),
            "applied_count": 0,
            "adjusted_symbols": [],
            "scan": (
                {
                    "symbols_scanned": scan_report["symbols_scanned"],
                    "nse_ca_available": scan_report["nse_ca_available"],
                    "unconfirmed_discontinuities": scan_report["unconfirmed_discontinuities"],
                    "mismatches_1d_1h": scan_report["mismatches_1d_1h"],
                }
                if scan_report is not None
                else None
            ),
        }

    apply_res = store.apply_corporate_actions(deduped, force=force)
    adjusted_syms: list[str] = list(apply_res.get("adjusted_symbols", []))

    fundamentals_res: dict[str, Any] | None = None
    if refresh_fundamentals and adjusted_syms:
        from .fundamentals import sync_fundamentals

        fundamentals_res = sync_fundamentals(
            store=store,
            symbols=adjusted_syms,
            force=True,
            fetch_index_archive=False,
        )

    return {
        "mode": "applied",
        "planned_count": len(deduped),
        "applied_count": len(apply_res.get("applied", [])),
        "skipped_count": len(apply_res.get("skipped", [])),
        "adjusted_symbols": adjusted_syms,
        "applied": apply_res.get("applied", []),
        "skipped": apply_res.get("skipped", []),
        "fundamentals_refresh": fundamentals_res,
    }


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _parse_symbols_csv(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    return parts or None


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Scan and repair NSE corporate actions (splits, bonuses, consolidations).",
    )
    parser.add_argument(
        "--scan",
        action="store_true",
        help="Dry-run audit of 1D/1H Parquet files for unadjusted corporate actions.",
    )
    parser.add_argument(
        "--repair",
        action="store_true",
        help="Repair confirmed unadjusted corporate actions (dry-run unless --apply is set).",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Persist repairs to Parquet + market_meta.sqlite (otherwise dry-run).",
    )
    parser.add_argument(
        "--manual",
        action="append",
        default=[],
        help=(
            "Explicit manual corporate action spec: "
            "SYMBOL:EX_DATE:PRICE_FACTOR[:ACTION_TYPE[:CUTOFF_DATE]] "
            "(for example CHOICEIN:2026-12-18:0.5:bonus or TRENT:2026-06-04:2/3:bonus:2026-01-01)."
        ),
    )
    parser.add_argument(
        "--symbols",
        default=None,
        help="Optional comma-separated symbols to scan/repair.",
    )
    parser.add_argument(
        "--since",
        default=None,
        help="Optional YYYY-MM-DD start date filter for scan/repair.",
    )
    parser.add_argument(
        "--db-dir",
        default=None,
        help="Optional custom market DB directory (defaults to backend/db).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Disable all network calls (NSE CA API and yfinance).",
    )
    parser.add_argument(
        "--no-nse",
        action="store_true",
        help="Skip NSE Corporate Actions API lookup.",
    )
    parser.add_argument(
        "--no-yfinance",
        action="store_true",
        help="Skip yfinance splits lookup.",
    )
    parser.add_argument(
        "--refresh-fundamentals",
        action="store_true",
        help="Force-refresh Yahoo Finance fundamentals for adjusted symbols after --apply.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow re-applying even if (symbol, ex_date) already exists in corporate_actions.",
    )
    parser.add_argument(
        "--summary-json",
        default=None,
        help="Optional path to write structured JSON report.",
    )
    args = parser.parse_args(argv)

    from .storage import MarketDataStore, get_store

    store = MarketDataStore(db_dir=args.db_dir) if args.db_dir else get_store()
    since_dt = _parse_nse_ex_date(args.since) if args.since else None
    if args.since and since_dt is None:
        raise ValueError(f"Invalid --since date {args.since!r}; expected YYYY-MM-DD.")

    use_nse = not (args.offline or args.no_nse)
    use_yf = not (args.offline or args.no_yfinance)
    symbols_list = _parse_symbols_csv(args.symbols)

    if args.repair or args.manual:
        report = repair_store_corporate_actions(
            store=store,
            symbols=symbols_list,
            since=since_dt,
            apply=args.apply,
            use_nse=use_nse,
            use_yfinance=use_yf,
            manual_specs=list(args.manual) if args.manual else None,
            refresh_fundamentals=args.refresh_fundamentals,
            force=args.force,
        )
    else:
        raw_scan = scan_store_corporate_actions(
            store=store,
            symbols=symbols_list,
            since=since_dt,
            use_nse=use_nse,
            use_yfinance=use_yf,
        )
        report = {
            **raw_scan,
            "confirmed_repairs": [asdict(a) for a in raw_scan["confirmed_repairs"]],
        }

    if args.summary_json:
        _write_json_atomic(Path(args.summary_json), report)

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
