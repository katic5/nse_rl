"""Human-readable match reason chips and recommendation explanations."""

from __future__ import annotations

import re

from backend.engine.features import (
    FACTOR_LABELS,
    ChartBaseFeatures,
    IndicatorFeatureBundle,
    NormalizedIndicator,
)

_ACRONYM_RE = re.compile(
    r"\b(?:52w|ma\d*|ema\d*|rsi|macd|bb|ath)\b",
    re.IGNORECASE,
)


def _lowercase_preserving_acronyms(text: str) -> str:
    """Lowercase prose phrase while keeping trading acronyms (52W, MA, RSI) uppercase."""
    return _ACRONYM_RE.sub(lambda m: m.group(0).upper(), text.lower())


def explain_similarity_match(
    query_base: ChartBaseFeatures,
    cand_base: ChartBaseFeatures,
    query_ind: IndicatorFeatureBundle | None,
    cand_ind: IndicatorFeatureBundle | None,
    active_indicators: list[NormalizedIndicator],
    candle_score: float,
    indicator_score: float | None,
    is_fallback: bool = False,
    fallback_reason: str | None = None,
    cand_sector: str | None = None,
) -> list[str]:
    """Build concise, trader-authentic match explanation chips (max 5 tags)."""
    reasons: list[str] = []

    if is_fallback:
        if fallback_reason:
            reasons.append(fallback_reason)
        elif cand_sector:
            reasons.append(f"Same sector: {cand_sector}")
        if candle_score >= 42.0:
            reasons.append("Partial candle resemblance")
        return reasons[:4]

    q_tags = query_base.candle_tags
    c_tags = cand_base.candle_tags

    # 1. Candlestick & structural geometry reasons
    if candle_score >= 70.0:
        reasons.append("Similar candle structure")
    elif candle_score >= 54.0:
        reasons.append("Matching price trajectory")

    if q_tags["breakout"] >= 0.60 and c_tags["breakout"] >= 0.55:
        reasons.append("Breakout setup")
    elif q_tags["breakdown"] >= 0.60 and c_tags["breakdown"] >= 0.55:
        reasons.append("Breakdown structure")
    elif q_tags["tight_now"] >= 0.62 and c_tags["tight_now"] >= 0.58:
        reasons.append("Tight consolidation base")
    elif q_tags["pullback"] >= 0.52 and c_tags["pullback"] >= 0.48:
        reasons.append("Pullback in uptrend")
    elif q_tags["oversold_reversal"] >= 0.55 and c_tags["oversold_reversal"] >= 0.50:
        reasons.append("Oversold bounce")
    elif q_tags["near_52w_high"] >= 0.78 and c_tags["near_52w_high"] >= 0.72:
        reasons.append("Near 52W high")

    # 2. Active semantic indicator reasons (ONLY for active indicators!)
    if active_indicators and query_ind is not None and cand_ind is not None:
        # Inter-MA relationships first (e.g. MA20 > MA50, golden cross)
        for pair_id, q_pair in query_ind.inter_ma_pairs.items():
            c_pair = cand_ind.inter_ma_pairs.get(pair_id)
            if c_pair is None:
                continue
            parts = q_pair.label.split("/")
            fast_lbl = parts[0] if len(parts) == 2 else "Fast MA"
            slow_lbl = parts[1] if len(parts) == 2 else "Slow MA"
            if q_pair.tags["golden_cross"] >= 0.55 and c_pair.tags["golden_cross"] >= 0.50:
                reasons.append(f"{fast_lbl}/{slow_lbl} bullish cross")
            elif q_pair.tags["death_cross"] >= 0.55 and c_pair.tags["death_cross"] >= 0.50:
                reasons.append(f"{fast_lbl}/{slow_lbl} bearish cross")
            elif q_pair.tags["alignment"] >= 0.28 and c_pair.tags["alignment"] >= 0.28:
                reasons.append(f"{fast_lbl} > {slow_lbl}")
            elif q_pair.tags["alignment"] <= -0.28 and c_pair.tags["alignment"] <= -0.28:
                reasons.append(f"{fast_lbl} < {slow_lbl}")

        # Individual indicator events
        for ind in active_indicators:
            q_feat = query_ind.per_indicator.get(ind.id)
            c_feat = cand_ind.per_indicator.get(ind.id)
            if q_feat is None or c_feat is None or not q_feat.valid or not c_feat.valid:
                continue
            qt = q_feat.tags
            ct = c_feat.tags

            if ind.type in ("sma", "ema"):
                lbl = ind.label
                if qt["cross_up"] >= 0.50 and ct["cross_up"] >= 0.45:
                    reasons.append(f"Breaking above {lbl}")
                elif qt["cross_down"] >= 0.50 and ct["cross_down"] >= 0.45:
                    reasons.append(f"Breaking below {lbl}")
                elif qt["support"] >= 0.48 and ct["support"] >= 0.42:
                    reasons.append(f"Support near {lbl}")
                elif qt["resistance"] >= 0.48 and ct["resistance"] >= 0.42:
                    reasons.append(f"Resistance near {lbl}")
                elif qt["above_regime"] >= 0.55 and ct["above_regime"] >= 0.55:
                    reasons.append(f"Holding above {lbl}")
                elif qt["above_regime"] <= -0.55 and ct["above_regime"] <= -0.55:
                    reasons.append(f"Trading below {lbl}")

            elif ind.type == "rsi":
                q_rsi = qt["rsi"]
                c_rsi = ct["rsi"]
                if q_rsi >= 80.0 and c_rsi >= 80.0:
                    reasons.append("RSI > 80")
                elif q_rsi >= 70.0 and c_rsi >= 70.0:
                    reasons.append("RSI overbought (70+)")
                elif q_rsi <= 30.0 and c_rsi <= 30.0:
                    reasons.append("RSI < 30")
                elif q_rsi <= 40.0 and c_rsi <= 40.0:
                    reasons.append("RSI oversold zone")
                elif abs(q_rsi - c_rsi) <= 9.0:
                    reasons.append(f"Similar RSI (~{round(c_rsi)})")

            elif ind.type == "volume":
                if qt["surge"] >= 0.52 and ct["surge"] >= 0.48:
                    reasons.append("Recent volume surge")
                elif qt["dryup"] >= 0.52 and ct["dryup"] >= 0.48:
                    reasons.append("Volume contraction")
                elif qt["up_balance"] >= 0.35 and ct["up_balance"] >= 0.35:
                    reasons.append("Strong buying volume")

            elif ind.type == "macd":
                if qt["bull_cross"] >= 0.48 and ct["bull_cross"] >= 0.45:
                    reasons.append("MACD bullish crossover")
                elif qt["bear_cross"] >= 0.48 and ct["bear_cross"] >= 0.45:
                    reasons.append("MACD bearish crossover")
                elif qt["hist_norm"] >= 0.35 and ct["hist_norm"] >= 0.35 and qt["hist_slope"] > 0 and ct["hist_slope"] > 0:
                    reasons.append("MACD momentum expanding")
                elif qt["above_zero"] >= 0.45 and ct["above_zero"] >= 0.45:
                    reasons.append("MACD above zero")
                elif qt["above_zero"] <= -0.45 and ct["above_zero"] <= -0.45:
                    reasons.append("MACD below zero")

            elif ind.type == "bb":
                if qt["squeeze"] >= 0.52 and ct["squeeze"] >= 0.48:
                    reasons.append("Bollinger squeeze")
                elif qt["upper_break"] >= 0.52 and ct["upper_break"] >= 0.48:
                    reasons.append("Upper band breakout")
                elif qt["lower_break"] >= 0.52 and ct["lower_break"] >= 0.48:
                    reasons.append("Lower band test")
                elif abs(qt["pct_b"] - ct["pct_b"]) <= 0.20:
                    reasons.append("Similar Bollinger position")

    if not reasons:
        if indicator_score is not None and indicator_score >= 65.0:
            reasons.append("Aligned indicator regime")
        else:
            reasons.append("Related chart structure")

    # Deduplicate while preserving order
    deduped: list[str] = []
    seen: set[str] = set()
    for r in reasons:
        if r not in seen:
            seen.add(r)
            deduped.append(r)
    return deduped[:5]


def explain_recommendation(
    cand_base: ChartBaseFeatures,
    rec_type: str,
    cluster_label: str | None = None,
    probe_hypothesis: str | None = None,
    highlight_factors: list[str] | None = None,
    disliked_factors: list[str] | None = None,
) -> tuple[str, list[str]]:
    """Build explanation prose and compact reason chips for a For You card."""
    f = cand_base.factor_scores
    disliked_set = set(disliked_factors or ())
    reasons: list[str] = []

    if f.get("breakout_strength", 0.0) >= 0.62:
        reasons.append("Fresh breakout")
    if f.get("tight_base_before", 0.0) >= 0.62:
        reasons.append("Tight consolidation coil")
    if f.get("near_52w_high", 0.0) >= 0.78:
        reasons.append(f"Within {abs(cand_base.near_52w_high_pct):.1f}% of 52W high")
    if f.get("volume_surge", 0.0) >= 0.60 and cand_base.has_volume:
        reasons.append("Recent volume surge")
    if f.get("ma_support_alignment", 0.0) >= 0.65:
        reasons.append("MA20 > MA50 support")
    if f.get("pullback_setup", 0.0) >= 0.55:
        reasons.append("Uptrend pullback")
    if f.get("oversold_reversal", 0.0) >= 0.58:
        reasons.append("Oversold reversal")

    # Subtle candle & price-action chips
    if "upper_wick_rejection" in disliked_set and f.get("upper_wick_rejection", 0.5) <= 0.22:
        reasons.append("Low upper-wick rejection")
    if (
        f.get("clean_candle_bodies", 0.0) >= 0.72
        and f.get("upper_wick_rejection", 0.0) <= 0.25
        and len(reasons) < 4
    ):
        reasons.append("Clean candle bodies")
    if f.get("lower_wick_demand", 0.0) >= 0.68 and len(reasons) < 4:
        reasons.append("Long lower demand wick")
    if f.get("trend_smoothness", 0.0) >= 0.74 and len(reasons) < 4:
        reasons.append("Smooth trend progression")
    if f.get("gap_activity", 0.0) >= 0.75 and len(reasons) < 4:
        reasons.append("Recent price gap")
    if f.get("volatility_expansion", 0.0) >= 0.78 and len(reasons) < 4:
        reasons.append("Wide range bars")

    if f.get("trend_momentum", 0.0) >= 0.70 and len(reasons) < 3:
        reasons.append("Strong trend momentum")
    if f.get("candle_bullish_thrust", 0.0) >= 0.68 and len(reasons) < 3:
        reasons.append("Bullish candle thrust")

    if not reasons:
        top_keys = sorted(f.keys(), key=lambda k: f[k], reverse=True)[:2]
        reasons = [FACTOR_LABELS.get(k, k) for k in top_keys]

    if rec_type == "explore" and probe_hypothesis:
        explanation = probe_hypothesis
    elif rec_type == "cold_start":
        style = cluster_label or "Market Archetype"
        top_chip = _lowercase_preserving_acronyms(reasons[0]) if reasons else "clean structure"
        explanation = f"Featured {style} setup showing {top_chip}."
    else:
        style = cluster_label or "your liked setups"
        if highlight_factors:
            labels = [
                _lowercase_preserving_acronyms(FACTOR_LABELS.get(k, k))
                for k in highlight_factors[:2]
            ]
            joined = " and ".join(labels)
            if (
                "upper_wick_rejection" in disliked_set
                and f.get("upper_wick_rejection", 0.5) <= 0.22
            ):
                explanation = (
                    f"Matches your {style} style with strong {joined}, avoiding upper-wick rejection."
                )
            else:
                explanation = f"Matches your {style} style with strong {joined}."
        else:
            explanation = f"Matches your {style} preference cluster."

    return explanation, reasons[:4]
