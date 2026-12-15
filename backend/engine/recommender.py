"""Multi-modal Reinforcement Learning & Active Exploration Preference Engine.

Core design principles:
1. Snapshot fidelity: learns strictly from frozen chart structure and 10
   interpretable structural factors captured at feedback time — NEVER ticker ID.
2. No ticker blacklisting: only exact already-rated (symbol, timeframe, window_end)
   snapshots are excluded from fresh recommendations. If a previously disliked
   ticker later forms a chart structure the user likes, it is recommended.
3. Multi-modal preferences: adaptive prototype clustering discovers distinct
   liked trading styles (e.g. post-breakout vs pre-breakout tight base near 52W
   high) and allocates Exploit slots across ALL liked clusters.
4. Incomplete feedback & Active Exploration: maintains a Bayesian linear
   posterior w ~ N(mu, Sigma) over structural factors and pairs posterior
   information gain (x^T Sigma x) with counterfactual factor-isolation probes
   to actively disambiguate what the trader truly values.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from backend.engine.explainer import explain_recommendation
from backend.engine.features import (
    EPS,
    FACTOR_KEYS,
    FACTOR_LABELS,
    ChartBaseFeatures,
    TimeframeFeatureIndex,
    UniverseEntry,
    UniverseFeatureCache,
)
from backend.engine.similarity import _ensure_index

CLUSTER_SPLIT_THRESHOLD = 0.62
MAX_CLUSTERS = 6
PRIOR_PRECISION = 1.2
OBS_NOISE_VAR = 0.40
CONTRASTIVE_NOISE_VAR = 0.30
MAX_CONTRASTIVE_LIKES_PER_DISLIKE = 3
FACTOR_DIM_SCALE = 10.0 / len(FACTOR_KEYS)


# ---------------------------------------------------------------------------
# Cold-start diverse Nifty 500 showcase archetypes
# ---------------------------------------------------------------------------

_COLD_START_ARCHETYPES: list[tuple[str, str, dict[str, float]]] = [
    (
        "arch_breakout",
        "Fresh Breakout",
        {
            "breakout_strength": 0.42,
            "candle_bullish_thrust": 0.28,
            "volume_surge": 0.18,
            "near_52w_high": 0.12,
        },
    ),
    (
        "arch_tight_base",
        "Near 52W High Tight Base",
        {
            "tight_base_before": 0.40,
            "near_52w_high": 0.40,
            "breakout_strength": -0.35,  # explicitly pre-breakout coil
            "ma_support_alignment": 0.20,
        },
    ),
    (
        "arch_vol_surge",
        "Volume Surge Momentum",
        {
            "volume_surge": 0.45,
            "trend_momentum": 0.30,
            "candle_bullish_thrust": 0.25,
        },
    ),
    (
        "arch_ma_pullback",
        "MA Support Pullback",
        {
            "pullback_setup": 0.45,
            "ma_support_alignment": 0.35,
            "trend_momentum": 0.20,
        },
    ),
    (
        "arch_trend_leader",
        "52W High Trend Leader",
        {
            "trend_momentum": 0.42,
            "near_52w_high": 0.38,
            "ma_support_alignment": 0.20,
        },
    ),
    (
        "arch_oversold",
        "Oversold Reversal Setup",
        {
            "oversold_reversal": 0.65,
            "rsi_extremity": 0.20,
            "candle_bullish_thrust": 0.15,
        },
    ),
]


# ---------------------------------------------------------------------------
# Snapshot parsing & Bayesian posterior
# ---------------------------------------------------------------------------


@dataclass
class _ParsedSnapshot:
    id: str
    symbol: str
    timeframe: str
    window_end: str
    action: str  # "like" | "dislike"
    factor_vec: np.ndarray  # shape (18,) in [0, 1]
    present_mask: np.ndarray  # shape (18,) bool (handles legacy 10-factor snapshots)
    struct_vec: np.ndarray | None  # optional base_vector


@dataclass
class _ClusterState:
    id: str
    label: str
    size: int
    factor_centroid: np.ndarray  # shape (18,)
    struct_centroid: np.ndarray | None
    top_factors: list[str]
    example_symbols: list[str]


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _parse_snapshots(feedback_snapshots: list[Any] | None) -> list[_ParsedSnapshot]:
    """Normalize dict or Pydantic FeedbackSnapshot objects into numeric records."""
    if not feedback_snapshots:
        return []

    parsed: list[_ParsedSnapshot] = []
    for idx, raw in enumerate(feedback_snapshots):
        if isinstance(raw, _ParsedSnapshot):
            parsed.append(raw)
            continue
        action = str(_get_field(raw, "action", "")).strip().lower()
        if action not in ("like", "dislike"):
            continue
        f_dict = _get_field(raw, "factor_scores") or {}
        present = np.asarray(
            [k in f_dict and f_dict[k] is not None for k in FACTOR_KEYS],
            dtype=bool,
        )
        f_vec = np.asarray(
            [
                float(np.clip(float(f_dict[k]), 0.0, 1.0)) if present[j] else 0.5
                for j, k in enumerate(FACTOR_KEYS)
            ],
            dtype=np.float64,
        )
        raw_fv = _get_field(raw, "feature_vector")
        s_vec: np.ndarray | None = None
        if raw_fv is not None and len(raw_fv) > 0:
            arr = np.asarray(raw_fv, dtype=np.float64)
            norm = float(np.linalg.norm(arr))
            if norm > EPS and np.all(np.isfinite(arr)):
                s_vec = arr / norm

        parsed.append(
            _ParsedSnapshot(
                id=str(_get_field(raw, "id", f"fb_{idx}")),
                symbol=str(_get_field(raw, "symbol", "")),
                timeframe=str(_get_field(raw, "timeframe", "1D")),
                window_end=str(_get_field(raw, "window_end", "")),
                action=action,
                factor_vec=f_vec,
                present_mask=present,
                struct_vec=s_vec,
            )
        )
    return parsed


def _trimmed_macro_similarity(
    like_snap: _ParsedSnapshot, dislike_snap: _ParsedSnapshot
) -> float:
    """Measure structural closeness ignoring up to 3 largest differing subtle factors."""
    shared = like_snap.present_mask & dislike_snap.present_mask
    n_shared = int(np.sum(shared))
    if n_shared < 4:
        return 0.0
    diffs = np.sort(np.abs(like_snap.factor_vec[shared] - dislike_snap.factor_vec[shared]))
    trim = min(3, max(0, n_shared - 4))
    trimmed = diffs[: n_shared - trim]
    trimmed_mse = float(np.mean(trimmed**2))
    return float(math.exp(-trimmed_mse / 0.065))


def _fit_bayesian_factor_model(
    snapshots: list[_ParsedSnapshot],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit near-miss contrastive Bayesian Ridge posterior w ~ N(mu, Sigma) over 18 factors.

    Combines standard per-snapshot observations with pairwise contrastive
    difference rows (x_L - x_D -> +1) weighted by trimmed macro similarity so
    subtle near-miss dislikes (e.g. long upper wicks on an otherwise clean
    breakout) are isolated accurately even from 1 Like + 1 Dislike.

    Returns (mu_weights in [-1, 1], Sigma covariance matrix, marginal_uncertainty in [0, 1]).
    """
    d = len(FACTOR_KEYS)
    prior_cov = (1.0 / PRIOR_PRECISION) * np.eye(d, dtype=np.float64)
    if not snapshots:
        return np.zeros(d, dtype=np.float64), prior_cov, np.ones(d, dtype=np.float64)

    # Center factor features around 0.5 -> [-1, 1]; missing legacy keys stay 0.0
    x_mat = np.vstack([2.0 * (s.factor_vec - 0.5) for s in snapshots])
    y_vec = np.asarray([1.0 if s.action == "like" else -1.0 for s in snapshots], dtype=np.float64)

    precision = PRIOR_PRECISION * np.eye(d, dtype=np.float64) + (1.0 / OBS_NOISE_VAR) * (
        x_mat.T @ x_mat
    )
    rhs = (1.0 / OBS_NOISE_VAR) * (x_mat.T @ y_vec)

    # Pairwise contrastive updates between Likes and Dislikes
    likes = [s for s in snapshots if s.action == "like"]
    dislikes = [s for s in snapshots if s.action == "dislike"]
    if likes and dislikes:
        for d_snap in dislikes:
            scored_likes = [
                (l_snap, _trimmed_macro_similarity(l_snap, d_snap)) for l_snap in likes
            ]
            scored_likes.sort(key=lambda item: item[1], reverse=True)
            top_pairs = scored_likes[:MAX_CONTRASTIVE_LIKES_PER_DISLIKE]
            denom = sum(max(ms, 0.05) for _, ms in top_pairs)

            for l_snap, macro_sim in top_pairs:
                shared = l_snap.present_mask & d_snap.present_mask
                if int(np.sum(shared)) < 4:
                    continue
                shared_f = shared.astype(np.float64)
                delta = 2.0 * (l_snap.factor_vec - d_snap.factor_vec) * shared_f
                delta_norm = float(np.linalg.norm(delta))
                if delta_norm <= EPS:
                    continue

                rel_share = max(macro_sim, 0.05) / max(denom, EPS)
                pair_w = rel_share * (0.25 + 2.75 * (macro_sim**2))
                delta_scaled = delta / max(1.0, delta_norm / 1.8)
                inv_var = pair_w / CONTRASTIVE_NOISE_VAR
                precision += inv_var * np.outer(delta_scaled, delta_scaled)
                rhs += inv_var * 1.5 * delta_scaled

                # Near-miss subtle factor attribution when overall setup structure closely matches
                if macro_sim >= 0.45:
                    abs_delta = np.abs(delta)
                    max_abs_d = float(np.max(abs_delta))
                    if max_abs_d >= 0.55:
                        for j in range(d):
                            if not shared[j] or abs_delta[j] < 0.55:
                                continue
                            salience = float(abs_delta[j] / max_abs_d)
                            diag_w = rel_share * (macro_sim**2) * salience * 2.2
                            precision[j, j] += diag_w * float(delta[j] ** 2)
                            rhs[j] += (
                                diag_w
                                * math.copysign(1.25, float(delta[j]))
                                * float(abs_delta[j])
                            )

    sigma = np.linalg.inv(precision)
    mu_raw = sigma @ rhs

    # Map posterior mean smoothly into [-1, 1] for interpretable UI bars
    mu_bounded = np.tanh(mu_raw * 1.15)
    # Marginal uncertainty scaled so prior std = 1.0 and drops as independent evidence arrives
    prior_var = 1.0 / PRIOR_PRECISION
    uncertainties = np.clip(np.sqrt(np.maximum(np.diag(sigma), 0.0) / prior_var), 0.05, 1.0)
    return mu_bounded, sigma, uncertainties


# ---------------------------------------------------------------------------
# Multi-modal online clustering of liked snapshots
# ---------------------------------------------------------------------------


def _snapshot_distance(
    f_a: np.ndarray,
    s_a: np.ndarray | None,
    f_b: np.ndarray,
    s_b: np.ndarray | None,
) -> float:
    """Dimension-normalized distance between two chart snapshots."""
    f_dist = float(math.sqrt(float(np.sum((f_a - f_b) ** 2)) * FACTOR_DIM_SCALE))
    if s_a is not None and s_b is not None and len(s_a) == len(s_b):
        cos = float(np.clip(np.dot(s_a, s_b), -1.0, 1.0))
        s_dist = 1.0 - cos  # in [0, 2]
        return 0.72 * f_dist + 0.28 * s_dist
    return f_dist


def _name_cluster(centroid_f: np.ndarray) -> tuple[str, list[str]]:
    """Generate a concise, trader-authentic cluster label and top factor keys."""
    f = {k: float(centroid_f[i]) for i, k in enumerate(FACTOR_KEYS)}
    ranked = sorted(FACTOR_KEYS, key=lambda k: f[k], reverse=True)
    top_factors = [k for k in ranked if f[k] >= 0.52][:3] or ranked[:2]

    bo = f["breakout_strength"]
    tb = f["tight_base_before"]
    vol = f["volume_surge"]
    h52 = f["near_52w_high"]
    pb = f["pullback_setup"]
    ma = f["ma_support_alignment"]
    osr = f["oversold_reversal"]
    tr = f["trend_momentum"]

    if bo >= 0.58 and vol >= 0.55:
        label = "Breakout with Volume Surge"
    elif bo >= 0.58 and h52 >= 0.68:
        label = "52W High Breakout"
    elif bo >= 0.58 and tb >= 0.55:
        label = "Tight-Base Breakout"
    elif bo >= 0.58:
        label = "Momentum Breakout"
    elif bo < 0.45 and h52 >= 0.65 and tb >= 0.55:
        label = "Near 52W High Tight Base"
    elif bo < 0.45 and tb >= 0.58:
        label = "Pre-Breakout Tight Base"
    elif osr >= 0.55:
        label = "Oversold Reversal Bounce"
    elif pb >= 0.50 and ma >= 0.52:
        label = "MA Support Pullback"
    elif ma >= 0.62 and tr >= 0.58:
        label = "MA Support Uptrend"
    elif vol >= 0.58 and tr >= 0.55:
        label = "High-Volume Momentum"
    elif h52 >= 0.68 and tr >= 0.55:
        label = "52W High Trend Leader"
    else:
        lbl_a = FACTOR_LABELS[top_factors[0]]
        if len(top_factors) >= 2:
            label = f"{lbl_a} + {FACTOR_LABELS[top_factors[1]]}"
        else:
            label = lbl_a

    return label, top_factors


def _cluster_likes(likes: list[_ParsedSnapshot]) -> list[_ClusterState]:
    """Adaptive multi-prototype clustering preserving distinct liked trading styles."""
    if not likes:
        return []

    # Step 1: Online DP-means greedy assignment to discover natural mode count
    groups: list[list[_ParsedSnapshot]] = []
    f_centroids: list[np.ndarray] = []
    s_centroids: list[np.ndarray | None] = []

    def _recompute_centroid(
        members: list[_ParsedSnapshot],
    ) -> tuple[np.ndarray, np.ndarray | None]:
        fc = np.mean(np.vstack([m.factor_vec for m in members]), axis=0)
        valid_s = [m.struct_vec for m in members if m.struct_vec is not None]
        if valid_s and len({len(v) for v in valid_s}) == 1:
            sc_raw = np.mean(np.vstack(valid_s), axis=0)
            norm = float(np.linalg.norm(sc_raw))
            sc = sc_raw / norm if norm > EPS else None
        else:
            sc = None
        return fc, sc

    for snap in likes:
        if not groups:
            groups.append([snap])
            f_centroids.append(snap.factor_vec.copy())
            s_centroids.append(snap.struct_vec.copy() if snap.struct_vec is not None else None)
            continue

        dists = [
            _snapshot_distance(snap.factor_vec, snap.struct_vec, fc, sc)
            for fc, sc in zip(f_centroids, s_centroids)
        ]
        best_k = int(np.argmin(dists))
        if dists[best_k] <= CLUSTER_SPLIT_THRESHOLD or len(groups) >= MAX_CLUSTERS:
            groups[best_k].append(snap)
            fc, sc = _recompute_centroid(groups[best_k])
            f_centroids[best_k] = fc
            s_centroids[best_k] = sc
        else:
            groups.append([snap])
            f_centroids.append(snap.factor_vec.copy())
            s_centroids.append(snap.struct_vec.copy() if snap.struct_vec is not None else None)

    # Step 2: 2 quick Lloyd refinement passes for order invariance
    if len(groups) >= 2 and len(likes) > len(groups):
        for _ in range(2):
            new_groups: list[list[_ParsedSnapshot]] = [[] for _ in range(len(groups))]
            for snap in likes:
                dists = [
                    _snapshot_distance(snap.factor_vec, snap.struct_vec, fc, sc)
                    for fc, sc in zip(f_centroids, s_centroids)
                ]
                new_groups[int(np.argmin(dists))].append(snap)
            non_empty = [g for g in new_groups if g]
            groups = non_empty
            f_centroids = []
            s_centroids = []
            for g in groups:
                fc, sc = _recompute_centroid(g)
                f_centroids.append(fc)
                s_centroids.append(sc)

    # Step 3: Materialize clusters sorted by size desc, deduplicating identical labels cleanly
    order = sorted(range(len(groups)), key=lambda i: len(groups[i]), reverse=True)
    clusters: list[_ClusterState] = []
    label_counts: dict[str, int] = {}

    for rank, g_idx in enumerate(order):
        members = groups[g_idx]
        fc = f_centroids[g_idx]
        sc = s_centroids[g_idx]
        base_label, top_factors = _name_cluster(fc)
        label_counts[base_label] = label_counts.get(base_label, 0) + 1
        final_label = (
            base_label
            if label_counts[base_label] == 1
            else f"{base_label} #{label_counts[base_label]}"
        )
        # Recent unique example symbols
        examples: list[str] = []
        for m in reversed(members):
            if m.symbol and m.symbol not in examples:
                examples.append(m.symbol)
            if len(examples) >= 4:
                break
        clusters.append(
            _ClusterState(
                id=f"cluster_{rank + 1}",
                label=final_label,
                size=len(members),
                factor_centroid=fc,
                struct_centroid=sc,
                top_factors=top_factors,
                example_symbols=examples,
            )
        )
    return clusters


# ---------------------------------------------------------------------------
# Counterfactual Probe Generator (Active Exploration / Disambiguation)
# ---------------------------------------------------------------------------


@dataclass
class _ProbeSpec:
    keep_factors: list[str]
    drop_factors: list[str]
    hypothesis: str
    tag_label: str


def _build_counterfactual_probes(
    clusters: list[_ClusterState],
    mu: np.ndarray,
    uncertainties: np.ndarray,
    dislikes: list[_ParsedSnapshot],
) -> list[_ProbeSpec]:
    """Generate counterfactual factor-isolation hypotheses from liked clusters."""
    probes: list[_ProbeSpec] = []
    seen_keys: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()
    disliked_keys = {k for i, k in enumerate(FACTOR_KEYS) if float(mu[i]) <= -0.22}

    def _add(keep: list[str], drop: list[str], hyp: str, tag: str) -> None:
        if any(k in disliked_keys for k in keep):
            return
        sig = (tuple(sorted(keep)), tuple(sorted(drop)))
        if sig not in seen_keys:
            seen_keys.add(sig)
            probes.append(_ProbeSpec(keep_factors=keep, drop_factors=drop, hypothesis=hyp, tag_label=tag))

    # Detect whether the user ALREADY has a cluster for pre-breakout tight bases
    has_pre_breakout_cluster = any(
        c.factor_centroid[FACTOR_KEYS.index("tight_base_before")] >= 0.55
        and c.factor_centroid[FACTOR_KEYS.index("breakout_strength")] < 0.45
        for c in clusters
    )
    has_breakout_cluster = any(
        c.factor_centroid[FACTOR_KEYS.index("breakout_strength")] >= 0.55
        for c in clusters
    )

    for cl in clusters:
        f = {k: float(cl.factor_centroid[i]) for i, k in enumerate(FACTOR_KEYS)}

        # Case 1: Liked a breakout -> probe tight base BEFORE breakout!
        if f["breakout_strength"] >= 0.55:
            if not has_pre_breakout_cluster:
                keep_pre = ["tight_base_before"]
                if f["near_52w_high"] >= 0.55:
                    keep_pre.append("near_52w_high")
                _add(
                    keep=keep_pre,
                    drop=["breakout_strength"],
                    hyp=(
                        "Exploring: Tight consolidation base near highs before breakout — "
                        "testing if you also like pre-breakout coils."
                        if "near_52w_high" in keep_pre
                        else "Exploring: Tight range consolidation before breakout — "
                        "testing if the pre-breakout coil interests you."
                    ),
                    tag="Probe: Pre-Breakout Coil",
                )
            if f["volume_surge"] >= 0.52:
                _add(
                    keep=["breakout_strength"],
                    drop=["volume_surge"],
                    hyp=(
                        "Exploring: Price breakout without a volume surge — "
                        "testing whether price geometry alone drives your preference."
                    ),
                    tag="Probe: Quiet Breakout",
                )
            _add(
                keep=["pullback_setup", "ma_support_alignment"],
                drop=["breakout_strength"],
                hyp=(
                    "Exploring: Uptrend pullback to MA support — "
                    "testing if you prefer dip entries in strong trends as well."
                ),
                tag="Probe: MA Pullback",
            )

        # Case 2: Liked a pre-breakout tight base -> probe confirmed breakout!
        if (
            f["tight_base_before"] >= 0.55
            and f["breakout_strength"] < 0.48
            and not has_breakout_cluster
        ):
            _add(
                keep=["breakout_strength", "near_52w_high"]
                if f["near_52w_high"] >= 0.55
                else ["breakout_strength", "tight_base_before"],
                drop=[],
                hyp=(
                    "Exploring: Confirmed breakout out of a tight base — "
                    "testing if you also like entries right after the breakout trigger."
                ),
                tag="Probe: Post-Breakout Trigger",
            )

        # Case 3: Liked volume surge near 52W high -> isolate mid-range volume surge
        if f["volume_surge"] >= 0.55 and f["near_52w_high"] >= 0.55:
            _add(
                keep=["volume_surge", "candle_bullish_thrust"],
                drop=["near_52w_high"],
                hyp=(
                    "Exploring: Volume surge away from 52W highs — "
                    "testing whether volume expansion matters outside high bases."
                ),
                tag="Probe: Mid-Range Volume Surge",
            )

        # Case 3b: Subtle price-action probes (clean bodies, lower demand wicks, unextended smooth trends)
        if (
            f["trend_momentum"] >= 0.55
            and float(uncertainties[FACTOR_KEYS.index("extension_from_ma")]) >= 0.62
        ):
            _add(
                keep=["trend_smoothness", "ma_support_alignment"],
                drop=["extension_from_ma"],
                hyp=(
                    "Exploring: Smooth trend near MA20 without extension — "
                    "testing if you prefer unextended entries over stretched rallies."
                ),
                tag="Probe: Smooth Unextended Trend",
            )
        if (
            f["clean_candle_bodies"] >= 0.60
            and "lower_wick_demand" not in disliked_keys
            and float(uncertainties[FACTOR_KEYS.index("lower_wick_demand")]) >= 0.65
        ):
            _add(
                keep=["lower_wick_demand", "ma_support_alignment"],
                drop=["upper_wick_rejection"],
                hyp=(
                    "Exploring: Long lower demand wicks near support — "
                    "testing if you like intraday dip-buying tails."
                ),
                tag="Probe: Lower Demand Wicks",
            )

        # Case 4: Generic pairwise factor isolation among co-occurring high factors
        high_factors = [k for k in FACTOR_KEYS if f[k] >= 0.55 and k not in disliked_keys]
        # Prioritize pairs with highest posterior uncertainty
        high_factors.sort(key=lambda k: float(uncertainties[FACTOR_KEYS.index(k)]), reverse=True)
        for i in range(min(len(high_factors), 3)):
            for j in range(min(len(high_factors), 3)):
                if i == j:
                    continue
                keep_k = high_factors[i]
                drop_k = high_factors[j]
                _add(
                    keep=[keep_k],
                    drop=[drop_k],
                    hyp=(
                        f"Exploring: Strong {FACTOR_LABELS[keep_k]} without "
                        f"{FACTOR_LABELS[drop_k]} — isolating what you liked."
                    ),
                    tag=f"Probe: {FACTOR_LABELS[keep_k]}",
                )

    # Case 5: User only has dislikes so far -> probe distinct healthy archetypes
    if not probes:
        disliked_avg = (
            np.mean(np.vstack([d.factor_vec for d in dislikes]), axis=0)
            if dislikes
            else np.full(len(FACTOR_KEYS), 0.5)
        )
        candidate_probes = [
            (["tight_base_before", "near_52w_high"], ["breakout_strength"], "Probe: Tight Base Near Highs"),
            (["breakout_strength", "volume_surge"], [], "Probe: Volume Breakout"),
            (["ma_support_alignment", "pullback_setup"], [], "Probe: MA Support Pullback"),
            (["oversold_reversal"], [], "Probe: Oversold Reversal"),
        ]
        # Prefer probes furthest from disliked average
        for keep, drop, tag in candidate_probes:
            avg_disliked_keep = float(
                np.mean([disliked_avg[FACTOR_KEYS.index(k)] for k in keep])
            )
            if avg_disliked_keep < 0.72:
                names = " + ".join(FACTOR_LABELS[k] for k in keep)
                _add(
                    keep=keep,
                    drop=drop,
                    hyp=f"Exploring: {names} setup to map your preferred chart style.",
                    tag=tag,
                )

    return probes[:8]


# ---------------------------------------------------------------------------
# Taste Profile Summary
# ---------------------------------------------------------------------------


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    """Format a count with grammatically accurate singular/plural noun."""
    noun = singular if count == 1 else (plural or f"{singular}s")
    return f"{count} {noun}"


def get_taste_profile(feedback_snapshots: list[Any] | None) -> dict[str, Any]:
    """Summarize learned multi-modal clusters, factor beliefs, and uncertainties."""
    parsed = _parse_snapshots(feedback_snapshots)
    likes = [s for s in parsed if s.action == "like"]
    dislikes = [s for s in parsed if s.action == "dislike"]
    total = len(parsed)

    mu, _, uncertainties = _fit_bayesian_factor_model(parsed)
    clusters = _cluster_likes(likes)

    likes_txt = _plural(len(likes), "like")
    dislikes_txt = _plural(len(dislikes), "dislike")

    if total == 0:
        stage = "cold_start"
        summary = (
            "No feedback yet. Showing diverse Nifty 500 setups so you can Like or "
            "Dislike charts to teach the engine your eye."
        )
    elif len(clusters) >= 2:
        stage = "multi_modal"
        names = ", ".join(c.label for c in clusters[:3])
        summary = (
            f"Learned {len(clusters)} distinct styles ({names}) from "
            f"{likes_txt} and {dislikes_txt}, while probing uncertain factors."
        )
    elif total < 4:
        stage = "warming_up"
        top_lbl = clusters[0].label if clusters else "chart structure"
        summary = (
            f"Warming up on {top_lbl} ({likes_txt}, {dislikes_txt}). "
            "Blending top matches with active factor probes."
        )
    else:
        stage = "personalized"
        top_lbl = clusters[0].label if clusters else "your preferred setups"
        summary = (
            f"Personalized around {top_lbl} from {likes_txt} and "
            f"{dislikes_txt}, with active exploration for adjacent setups."
        )

    factor_beliefs: list[dict[str, Any]] = []
    for i, key in enumerate(FACTOR_KEYS):
        w = float(mu[i])
        u = float(uncertainties[i])
        if total == 0:
            status = "neutral"
        elif w >= 0.20 and u <= 0.78:
            status = "liked"
        elif w <= -0.20 and u <= 0.78:
            status = "disliked"
        elif u >= 0.65:
            status = "exploring"
        elif w >= 0.12:
            status = "liked"
        elif w <= -0.12:
            status = "disliked"
        else:
            status = "neutral"

        factor_beliefs.append(
            {
                "factor": key,
                "label": FACTOR_LABELS[key],
                "weight": round(w, 4),
                "uncertainty": round(u, 4),
                "status": status,
            }
        )

    # Sort beliefs: confident Liked / Disliked first, then Exploring, then Neutral
    _status_tier = {"liked": 0, "disliked": 0, "exploring": 1, "neutral": 2}
    factor_beliefs.sort(
        key=lambda fb: (
            _status_tier.get(fb["status"], 2),
            -abs(fb["weight"]),
            fb["uncertainty"],
        )
    )

    cluster_payload = [
        {
            "id": c.id,
            "label": c.label,
            "size": c.size,
            "top_factors": c.top_factors,
            "example_symbols": c.example_symbols,
        }
        for c in clusters
    ]

    return {
        "total_likes": len(likes),
        "total_dislikes": len(dislikes),
        "learning_stage": stage,
        "summary": summary,
        "clusters": cluster_payload,
        "factor_beliefs": factor_beliefs,
    }


# ---------------------------------------------------------------------------
# Main "For You" Recommender
# ---------------------------------------------------------------------------


def _build_for_you_item(
    meta: UniverseEntry,
    base: ChartBaseFeatures,
    timeframe: str,
    affinity_score: float,
    rec_type: str,
    cluster_id: str | None = None,
    cluster_label: str | None = None,
    probe_hypothesis: str | None = None,
    highlight_factors: list[str] | None = None,
    disliked_factors: list[str] | None = None,
) -> dict[str, Any]:
    explanation, reasons = explain_recommendation(
        cand_base=base,
        rec_type=rec_type,
        cluster_label=cluster_label,
        probe_hypothesis=probe_hypothesis,
        highlight_factors=highlight_factors,
        disliked_factors=disliked_factors,
    )
    return {
        "symbol": meta.symbol,
        "name": meta.name,
        "sector": meta.sector,
        "industry": meta.industry or meta.sector,
        "asset_type": meta.asset_type,
        "timeframe": timeframe,
        "window_end": base.window_end,
        "affinity_score": round(float(np.clip(affinity_score, 0.0, 99.9)), 1),
        "recommendation_type": rec_type,
        "cluster_id": cluster_id,
        "cluster_label": cluster_label,
        "probe_hypothesis": probe_hypothesis,
        "explanation": explanation,
        "reasons": reasons,
        "factor_scores": dict(base.factor_scores),
        "last_close": round(base.last_close, 4),
        "change_pct": round(base.change_pct, 3),
        "near_52w_high_pct": round(base.near_52w_high_pct, 3),
    }


def _cold_start_recommend(
    index: TimeframeFeatureIndex,
    timeframe: str,
    limit: int,
    exclude_snapshots: set[tuple[str, str, str]],
) -> list[dict[str, Any]]:
    """Return a balanced, high-signal multi-archetype showcase when 0 feedback exists."""
    n = len(index.bases)
    if n == 0:
        return []

    eligible = [
        i
        for i in range(n)
        if (index.symbols[i], timeframe, index.bases[i].window_end) not in exclude_snapshots
    ]
    if not eligible:
        return []

    # Score every eligible candidate against each archetype
    ranked_per_arch: list[tuple[str, str, list[tuple[int, float, list[str]]]]] = []
    for arch_id, arch_label, weights in _COLD_START_ARCHETYPES:
        scored: list[tuple[int, float, list[str]]] = []
        pos_keys = [k for k, w in weights.items() if w > 0]
        pos_sum = sum(w for w in weights.values() if w > 0)
        for i in eligible:
            f = index.bases[i].factor_scores
            raw = 0.0
            for k, w in weights.items():
                if w >= 0:
                    raw += w * f[k]
                else:
                    # Negative weight rewards low value of that factor (e.g. pre-breakout)
                    raw += abs(w) * (1.0 - f[k])
            denom = pos_sum + sum(abs(w) for w in weights.values() if w < 0)
            score = (raw / max(denom, EPS)) * 100.0
            # Slight preference for stocks over indices on For You cold start
            if index.meta[i].asset_type == "index":
                score -= 4.0
            scored.append((i, score, pos_keys))
        scored.sort(key=lambda x: x[1], reverse=True)
        ranked_per_arch.append((arch_id, arch_label, scored))

    # Round-robin across archetypes with light sector diversity
    items: list[dict[str, Any]] = []
    chosen: set[int] = set()
    cursors = [0] * len(ranked_per_arch)

    while len(items) < limit:
        added_any = False
        for a_idx, (arch_id, arch_label, scored) in enumerate(ranked_per_arch):
            if len(items) >= limit:
                break
            while cursors[a_idx] < len(scored):
                cand_i, score, pos_keys = scored[cursors[a_idx]]
                cursors[a_idx] += 1
                if cand_i in chosen:
                    continue
                chosen.add(cand_i)
                items.append(
                    _build_for_you_item(
                        meta=index.meta[cand_i],
                        base=index.bases[cand_i],
                        timeframe=timeframe,
                        affinity_score=score,
                        rec_type="cold_start",
                        cluster_id=arch_id,
                        cluster_label=arch_label,
                        highlight_factors=pos_keys,
                    )
                )
                added_any = True
                break
        if not added_any:
            break

    return items


def recommend_for_you(
    universe: list[UniverseEntry | dict[str, Any]] | dict[str, UniverseEntry | dict[str, Any]] | None = None,
    feedback_snapshots: list[Any] | None = None,
    timeframe: str = "1D",
    limit: int = 18,
    mode: str = "all",
    cache: UniverseFeatureCache | None = None,
    explore_ratio: float = 0.28,
) -> dict[str, Any]:
    """Generate multi-modal personalized + active exploration recommendations."""
    t0 = time.perf_counter()
    index, _ = _ensure_index(universe, timeframe, cache)
    parsed = _parse_snapshots(feedback_snapshots)
    taste_profile = get_taste_profile(feedback_snapshots)

    # Suppress ONLY exact already-rated (symbol, timeframe, window_end) snapshots.
    # NEVER blacklist a ticker symbol across different chart dates/structures!
    rated_snapshots: set[tuple[str, str, str]] = {
        (s.symbol, s.timeframe, s.window_end) for s in parsed
    }

    if len(parsed) == 0:
        items = _cold_start_recommend(index, timeframe, limit, rated_snapshots)
        return {
            "timeframe": timeframe,
            "mode": mode,
            "items": items,
            "taste_profile": taste_profile,
            "compute_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    n = len(index.bases)
    eligible_mask = np.array(
        [
            (index.symbols[i], timeframe, index.bases[i].window_end) not in rated_snapshots
            for i in range(n)
        ],
        dtype=bool,
    )
    eligible_indices = np.flatnonzero(eligible_mask)

    if len(eligible_indices) == 0:
        return {
            "timeframe": timeframe,
            "mode": mode,
            "items": [],
            "taste_profile": taste_profile,
            "compute_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    likes = [s for s in parsed if s.action == "like"]
    dislikes = [s for s in parsed if s.action == "dislike"]
    mu, sigma, uncertainties = _fit_bayesian_factor_model(parsed)
    clusters = _cluster_likes(likes)

    # Vectorized factor matrix and structural matrix for all N symbols
    f_mat = index.factor_matrix  # (N, 18)
    x_mat = 2.0 * (f_mat - 0.5)  # (N, 18) in [-1, 1]
    base_unit = index.base_unit  # (N, D)

    # 1. Bayesian linear preference score & predictive uncertainty (LinUCB info gain)
    bayes_pred = np.tanh((x_mat @ mu) * 0.9)  # in [-1, 1]
    bayes_01 = 0.5 * (bayes_pred + 1.0)
    # Predictive std: sqrt(x_i^T Sigma x_i)
    quad_var = np.einsum("ij,jk,ik->i", x_mat, sigma, x_mat)
    pred_std = np.sqrt(np.maximum(quad_var, 0.0))
    max_std = float(np.max(pred_std[eligible_indices])) if len(eligible_indices) > 0 else 1.0
    info_gain_01 = pred_std / max(max_std, EPS)

    # 2. Dislike repulsion strictly in chart-structure + factor space (NEVER by ticker)
    dislike_sim_max = np.zeros(n, dtype=np.float64)
    for d_snap in dislikes:
        f_sq = np.sum((f_mat - d_snap.factor_vec[None, :]) ** 2, axis=1) * FACTOR_DIM_SCALE
        f_sim = np.exp(-f_sq / 1.15)
        if d_snap.struct_vec is not None and len(d_snap.struct_vec) == base_unit.shape[1]:
            cos_v = np.clip(base_unit @ d_snap.struct_vec, -1.0, 1.0)
            s_sim = 0.5 * (cos_v + 1.0)
            comb_d = 0.68 * f_sim + 0.32 * s_sim
        else:
            comb_d = f_sim
        dislike_sim_max = np.maximum(dislike_sim_max, comb_d)

    dislike_penalty = 0.55 * np.clip((dislike_sim_max - 0.58) / 0.42, 0.0, 1.0)

    # Explicit factor-level dislike penalty for strongly learned negative factors (mu <= -0.22)
    neg_mask = mu <= -0.22
    disliked_factor_keys = [FACTOR_KEYS[j] for j in range(len(FACTOR_KEYS)) if neg_mask[j]]
    if np.any(neg_mask):
        neg_weights = np.clip((-mu - 0.18) / 0.62, 0.0, 1.0) * neg_mask.astype(np.float64)
        excess = np.clip((f_mat - 0.50) / 0.50, 0.0, 1.0)
        weighted_excess = (excess @ neg_weights) / max(1.0, float(np.sum(neg_weights)))
        factor_dislike_penalty = 0.45 * np.clip(weighted_excess, 0.0, 1.0)
    else:
        factor_dislike_penalty = np.zeros(n, dtype=np.float64)

    total_dislike_penalty = np.clip(dislike_penalty + factor_dislike_penalty, 0.0, 0.85)

    # Dynamic Bayesian weight: elevate learned factor weights when both likes & dislikes exist
    bayes_w = (
        min(0.38, 0.30 + 0.02 * min(len(dislikes), 4))
        if (likes and dislikes)
        else 0.12
    )

    # 3. Multi-modal cluster affinities (N, K)
    k_clusters = len(clusters)
    cluster_aff = np.zeros((n, k_clusters), dtype=np.float64)
    for k_idx, cl in enumerate(clusters):
        f_sq = np.sum((f_mat - cl.factor_centroid[None, :]) ** 2, axis=1) * FACTOR_DIM_SCALE
        f_sim = np.exp(-f_sq / 1.35)
        if cl.struct_centroid is not None and len(cl.struct_centroid) == base_unit.shape[1]:
            cos_v = np.clip(base_unit @ cl.struct_centroid, -1.0, 1.0)
            s_sim = 0.5 * (cos_v + 1.0)
            aff = 0.68 * f_sim + 0.32 * s_sim
        else:
            aff = f_sim
        cluster_aff[:, k_idx] = np.clip(
            (1.0 - bayes_w) * aff + bayes_w * bayes_01 - total_dislike_penalty,
            0.0,
            1.0,
        )

    max_cluster_aff = (
        np.max(cluster_aff, axis=1)
        if k_clusters > 0
        else np.clip(bayes_01 - total_dislike_penalty, 0.0, 1.0)
    )

    # 4. Determine Exploit vs Explore slot budget
    norm_mode = (mode or "all").strip().lower()
    if norm_mode == "exploit":
        n_explore = 0
        n_exploit = limit
    elif norm_mode == "explore":
        n_exploit = 0
        n_explore = limit
    else:
        if k_clusters == 0:
            # Only dislikes exist: lean heavily into exploration
            n_explore = max(1, round(limit * 0.65))
            n_exploit = limit - n_explore
        else:
            n_explore = max(1, round(limit * explore_ratio))
            if limit >= 6:
                n_explore = max(2, n_explore)
            n_exploit = max(0, limit - n_explore)

    chosen: set[int] = set()
    exploit_items: list[dict[str, Any]] = []
    explore_items: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 5. EXPLOIT selection: round-robin across ALL discovered clusters!
    # ------------------------------------------------------------------
    if n_exploit > 0:
        if k_clusters > 0:
            # Pre-rank eligible candidates per cluster
            per_cluster_ranked: list[list[int]] = []
            for k_idx in range(k_clusters):
                order = sorted(
                    eligible_indices.tolist(),
                    key=lambda idx_i: float(cluster_aff[idx_i, k_idx]),
                    reverse=True,
                )
                per_cluster_ranked.append(order)

            cursors = [0] * k_clusters
            while len(exploit_items) < n_exploit:
                progressed = False
                for k_idx, cl in enumerate(clusters):
                    if len(exploit_items) >= n_exploit:
                        break
                    ranked = per_cluster_ranked[k_idx]
                    while cursors[k_idx] < len(ranked):
                        cand_i = ranked[cursors[k_idx]]
                        cursors[k_idx] += 1
                        if cand_i in chosen:
                            continue
                        chosen.add(cand_i)
                        score = float(cluster_aff[cand_i, k_idx]) * 100.0
                        exploit_items.append(
                            _build_for_you_item(
                                meta=index.meta[cand_i],
                                base=index.bases[cand_i],
                                timeframe=timeframe,
                                affinity_score=score,
                                rec_type="exploit",
                                cluster_id=cl.id,
                                cluster_label=cl.label,
                                highlight_factors=cl.top_factors,
                                disliked_factors=disliked_factor_keys,
                            )
                        )
                        progressed = True
                        break
                if not progressed:
                    break
        else:
            # Only dislikes recorded: pick highest Bayesian score away from dislikes
            order = sorted(
                eligible_indices.tolist(),
                key=lambda idx_i: float(bayes_01[idx_i] - total_dislike_penalty[idx_i]),
                reverse=True,
            )
            for cand_i in order[:n_exploit]:
                chosen.add(cand_i)
                score = (
                    float(np.clip(bayes_01[cand_i] - total_dislike_penalty[cand_i], 0.0, 1.0))
                    * 100.0
                )
                exploit_items.append(
                    _build_for_you_item(
                        meta=index.meta[cand_i],
                        base=index.bases[cand_i],
                        timeframe=timeframe,
                        affinity_score=score,
                        rec_type="exploit",
                        cluster_id="bayes_safe",
                        cluster_label="Away From Disliked Style",
                        disliked_factors=disliked_factor_keys,
                    )
                )

    # ------------------------------------------------------------------
    # 6. EXPLORE selection: Counterfactual Factor Isolation + Info Gain
    # ------------------------------------------------------------------
    if n_explore > 0:
        probes = _build_counterfactual_probes(clusters, mu, uncertainties, dislikes)

        # Score eligible remaining candidates for each counterfactual probe
        probe_rankings: list[tuple[_ProbeSpec, list[tuple[int, float]]]] = []
        for probe in probes:
            keep_ids = [FACTOR_KEYS.index(k) for k in probe.keep_factors]
            drop_ids = [FACTOR_KEYS.index(k) for k in probe.drop_factors]

            scored_p: list[tuple[int, float]] = []
            for cand_i in eligible_indices.tolist():
                if cand_i in chosen:
                    continue
                f_row = f_mat[cand_i]
                keep_score = (
                    float(np.mean([f_row[j] for j in keep_ids])) if keep_ids else 0.5
                )
                drop_score = (
                    float(np.mean([1.0 - f_row[j] for j in drop_ids])) if drop_ids else 0.75
                )
                # Both keeping target factor HIGH and dropping contrasted factor LOW matter
                cf_fit = (keep_score ** 1.1) * (drop_score ** 1.1) if drop_ids else keep_score

                # Reward novelty away from already-saturated liked clusters (avoid repeating Exploit)
                novelty = 1.0 - 0.55 * float(max(0.0, (max_cluster_aff[cand_i] - 0.76) / 0.24))
                # Combine counterfactual fit with Bayesian predictive uncertainty & dislike safety
                probe_val = (
                    cf_fit
                    * (0.58 + 0.42 * float(info_gain_01[cand_i]))
                    * novelty
                    * (1.0 - float(total_dislike_penalty[cand_i]))
                )
                scored_p.append((cand_i, probe_val))

            scored_p.sort(key=lambda x: x[1], reverse=True)
            probe_rankings.append((probe, scored_p))

        # Round-robin across counterfactual probes so Explore covers multiple hypotheses
        p_cursors = [0] * len(probe_rankings)
        while len(explore_items) < n_explore and probe_rankings:
            progressed = False
            for p_idx, (probe, scored_p) in enumerate(probe_rankings):
                if len(explore_items) >= n_explore:
                    break
                while p_cursors[p_idx] < len(scored_p):
                    cand_i, p_val = scored_p[p_cursors[p_idx]]
                    p_cursors[p_idx] += 1
                    if cand_i in chosen:
                        continue
                    chosen.add(cand_i)
                    # Calibrate exploration score to intuitive 45-92 range
                    aff_score = float(np.clip(35.0 + p_val * 62.0, 20.0, 94.0))
                    explore_items.append(
                        _build_for_you_item(
                            meta=index.meta[cand_i],
                            base=index.bases[cand_i],
                            timeframe=timeframe,
                            affinity_score=aff_score,
                            rec_type="explore",
                            cluster_id=f"probe_{p_idx + 1}",
                            cluster_label=probe.tag_label,
                            probe_hypothesis=probe.hypothesis,
                            highlight_factors=probe.keep_factors,
                        )
                    )
                    progressed = True
                    break
            if not progressed:
                break

        # Fallback pure LinUCB uncertainty fill if probe pool ran dry
        if len(explore_items) < n_explore:
            rem = [i for i in eligible_indices.tolist() if i not in chosen]
            rem.sort(
                key=lambda i: float(info_gain_01[i]) * (1.0 - float(total_dislike_penalty[i])),
                reverse=True,
            )
            for cand_i in rem[: n_explore - len(explore_items)]:
                chosen.add(cand_i)
                aff_score = float(np.clip(45.0 + info_gain_01[cand_i] * 42.0, 30.0, 90.0))
                explore_items.append(
                    _build_for_you_item(
                        meta=index.meta[cand_i],
                        base=index.bases[cand_i],
                        timeframe=timeframe,
                        affinity_score=aff_score,
                        rec_type="explore",
                        cluster_id="probe_ucb",
                        cluster_label="Probe: High-Uncertainty Setup",
                        probe_hypothesis=(
                            "Exploring: High-uncertainty factor combination — "
                            "your feedback here rapidly sharpens your taste profile."
                        ),
                    )
                )

    # 7. Interleave Exploit and Explore cleanly (e.g. 2-3 Exploit cards, then 1 Explore card)
    if norm_mode == "exploit":
        final_items = exploit_items[:limit]
    elif norm_mode == "explore":
        final_items = explore_items[:limit]
    else:
        final_items = []
        e_ptr = 0
        x_ptr = 0
        stride = max(2, round(len(exploit_items) / max(1, len(explore_items))))
        while e_ptr < len(exploit_items) or x_ptr < len(explore_items):
            for _ in range(stride):
                if e_ptr < len(exploit_items):
                    final_items.append(exploit_items[e_ptr])
                    e_ptr += 1
            if x_ptr < len(explore_items):
                final_items.append(explore_items[x_ptr])
                x_ptr += 1
        final_items = final_items[:limit]

    return {
        "timeframe": timeframe,
        "mode": norm_mode,
        "items": final_items,
        "taste_profile": taste_profile,
        "compute_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
