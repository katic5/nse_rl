"""ML Quantitative Chart Similarity & Multi-Modal RL Preference Engine."""

from backend.engine.explainer import explain_recommendation, explain_similarity_match
from backend.engine.features import (
    FACTOR_KEYS,
    FACTOR_LABELS,
    STRUCTURAL_FACTORS,
    ChartBaseFeatures,
    IndicatorFeatureBundle,
    NormalizedIndicator,
    TimeframeFeatureIndex,
    UniverseEntry,
    UniverseFeatureCache,
    extract_base_features,
    extract_indicator_features,
    extract_snapshot_features,
    normalize_indicators,
)
from backend.engine.recommender import get_taste_profile, recommend_for_you
from backend.engine.similarity import (
    BENCHMARK_FALLBACK_INDICES,
    DEFAULT_SOFT_FLOOR,
    compute_weights,
    find_similar,
)

__all__ = [
    "BENCHMARK_FALLBACK_INDICES",
    "DEFAULT_SOFT_FLOOR",
    "FACTOR_KEYS",
    "FACTOR_LABELS",
    "STRUCTURAL_FACTORS",
    "ChartBaseFeatures",
    "IndicatorFeatureBundle",
    "NormalizedIndicator",
    "TimeframeFeatureIndex",
    "UniverseEntry",
    "UniverseFeatureCache",
    "compute_weights",
    "explain_recommendation",
    "explain_similarity_match",
    "extract_base_features",
    "extract_indicator_features",
    "extract_snapshot_features",
    "find_similar",
    "get_taste_profile",
    "normalize_indicators",
    "recommend_for_you",
]
