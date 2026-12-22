"""Pydantic v2 request and response contracts for the NSE Chart Similarity API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

Timeframe = Literal["1H", "1D", "1W"]
AssetType = Literal["index", "stock"]
FeedbackAction = Literal["like", "dislike"]
IndicatorType = Literal["sma", "ema", "volume", "rsi", "macd", "bb"]
IndicatorPane = Literal["main", "volume", "rsi", "macd"]
RecommendationType = Literal["exploit", "explore", "cold_start"]
ForYouMode = Literal["all", "exploit", "explore"]
LearningStage = Literal["cold_start", "warming_up", "personalized", "multi_modal"]
FactorStatus = Literal["liked", "disliked", "exploring", "neutral"]
InstrumentType = Literal["equity", "reit", "etf", "index"]
FundamentalSource = Literal[
    "yfinance", "yfinance_bo", "screener", "hybrid", "nse_index_archive", "metadata_only"
]
StatementBasis = Literal["consolidated", "standalone"]
StatementFormat = Literal["cr", "pct", "eps", "ratio"]
StatementEmphasis = Literal["normal", "subtotal", "total"]
FinancialSource = Literal["screener", "yfinance", "none"]

_INDICATOR_ALIASES: dict[str, IndicatorType] = {
    "ma": "sma",
    "sma": "sma",
    "ema": "ema",
    "vol": "volume",
    "volume": "volume",
    "rsi": "rsi",
    "macd": "macd",
    "bb": "bb",
    "bollinger": "bb",
    "bollinger_bands": "bb",
}


class IndicatorConfig(BaseModel):
    """Single active indicator configuration."""

    id: str | None = None
    type: IndicatorType
    params: dict[str, int | float | str] = Field(default_factory=dict)
    visible: bool = True
    color: str | None = None
    label: str | None = None

    @field_validator("type", mode="before")
    @classmethod
    def _normalize_type(cls, value: Any) -> Any:
        if isinstance(value, str):
            key = value.strip().lower()
            if key in _INDICATOR_ALIASES:
                return _INDICATOR_ALIASES[key]
        return value

    def canonical_id(self) -> str:
        """Build a stable identifier for this indicator configuration."""
        if self.id:
            return self.id
        if self.type in ("sma", "ema"):
            period = int(self.params.get("period", 20))
            return f"{self.type}_{period}"
        if self.type == "rsi":
            period = int(self.params.get("period", 14))
            return f"rsi_{period}"
        if self.type == "macd":
            fast = int(self.params.get("fast", 12))
            slow = int(self.params.get("slow", 26))
            signal = int(self.params.get("signal", 9))
            return f"macd_{fast}_{slow}_{signal}"
        if self.type == "bb":
            period = int(self.params.get("period", 20))
            std = float(self.params.get("std", 2.0))
            std_str = f"{std:g}"
            return f"bb_{period}_{std_str}"
        ma_period = int(self.params.get("ma_period", 20))
        return f"volume_{ma_period}"

    def display_label(self) -> str:
        """Build a short display label for UI pills and legends."""
        if self.label:
            return self.label
        if self.type == "sma":
            return f"MA{int(self.params.get('period', 20))}"
        if self.type == "ema":
            return f"EMA{int(self.params.get('period', 20))}"
        if self.type == "rsi":
            return f"RSI({int(self.params.get('period', 14))})"
        if self.type == "macd":
            fast = int(self.params.get("fast", 12))
            slow = int(self.params.get("slow", 26))
            signal = int(self.params.get("signal", 9))
            return f"MACD({fast},{slow},{signal})"
        if self.type == "bb":
            period = int(self.params.get("period", 20))
            std = float(self.params.get("std", 2.0))
            return f"BB({period},{std:g})"
        return "Volume"


class CandleBar(BaseModel):
    """Single OHLCV candle compatible with TradingView lightweight-charts.

    For 1D and 1W timeframes, `time` is a YYYY-MM-DD business day string.
    For 1H timeframe, `time` is a Unix epoch timestamp in seconds (int).
    """

    time: int | str
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0


class IndicatorPoint(BaseModel):
    """Single point on an indicator line series."""

    time: int | str
    value: float | None = None


class VolumePoint(BaseModel):
    """Single bar on a histogram series (Volume or MACD histogram)."""

    time: int | str
    value: float | None = None
    color: str | None = None


class IndicatorSeries(BaseModel):
    """Computed indicator series for the main chart and lower panes."""

    id: str
    type: IndicatorType
    label: str
    pane: IndicatorPane
    params: dict[str, int | float | str] = Field(default_factory=dict)
    color: str | None = None
    lines: dict[str, list[IndicatorPoint]] = Field(default_factory=dict)
    histogram: list[VolumePoint] = Field(default_factory=list)


class MiniIndicatorSeries(BaseModel):
    """Compact indicator series aligned 1:1 with `mini_candles` for card previews."""

    id: str
    type: IndicatorType
    label: str
    pane: IndicatorPane
    color: str | None = None
    values: list[float | None] = Field(default_factory=list)
    extra_lines: dict[str, list[float | None]] = Field(default_factory=dict)
    latest_value: float | None = None


class CurrentFeedback(BaseModel):
    """Feedback already recorded for the exact (symbol, timeframe, window_end) snapshot."""

    id: str
    action: FeedbackAction
    created_at: str


class HealthResponse(BaseModel):
    """Service health and market data coverage summary."""

    status: Literal["ok", "degraded", "warming"]
    universe_size: int
    stocks_loaded: int
    indices_loaded: list[str]
    latest_date: str | None = None
    timeframes_available: list[Timeframe]
    bhavcopy_last_sync: str | None = None
    fundamentals_last_sync: str | None = None
    financials_last_sync: str | None = None
    cache_ready: bool = False


class UniverseItem(BaseModel):
    """Single stock or benchmark index in the searchable universe."""

    symbol: str
    name: str
    sector: str
    industry: str | None = None
    asset_type: AssetType
    last_close: float
    change_pct: float
    near_52w_high_pct: float
    high_52w: float | None = None
    low_52w: float | None = None


class UniverseResponse(BaseModel):
    """Filtered list of symbols and sectors."""

    items: list[UniverseItem]
    total: int
    sectors: list[str]


class ChartStats(BaseModel):
    """Key price, range, and volume statistics for the chart header."""

    last_close: float
    prev_close: float
    change: float
    change_pct: float
    high_52w: float
    low_52w: float
    near_52w_high_pct: float
    volume: float
    avg_volume_20: float
    rel_volume: float


class ChartResponse(BaseModel):
    """Full chart payload for TradingView lightweight-charts."""

    symbol: str
    name: str
    sector: str
    industry: str | None = None
    asset_type: AssetType
    timeframe: Timeframe
    window_end: str
    candles: list[CandleBar]
    active_indicators: list[IndicatorConfig] = Field(default_factory=list)
    indicators: list[IndicatorSeries] = Field(default_factory=list)
    stats: ChartStats
    current_feedback: CurrentFeedback | None = None


class SimilarRequest(BaseModel):
    """Request payload for finding similar chart setups."""

    symbol: str
    timeframe: Timeframe = "1D"
    active_indicators: list[IndicatorConfig] = Field(default_factory=list)
    window_end: str | None = None
    limit: int = Field(default=12, ge=1, le=50)


class SimilarMatch(BaseModel):
    """Single ranked setup returned by the similarity engine."""

    symbol: str
    name: str
    sector: str
    asset_type: AssetType
    timeframe: Timeframe
    window_end: str
    similarity_score: float = Field(ge=0.0, le=100.0)
    candle_score: float = Field(ge=0.0, le=100.0)
    indicator_score: float | None = Field(default=None, ge=0.0, le=100.0)
    is_fallback: bool = False
    fallback_reason: str | None = None
    reasons: list[str] = Field(default_factory=list)
    last_close: float
    change_pct: float
    near_52w_high_pct: float
    mini_candles: list[CandleBar] = Field(default_factory=list)
    mini_indicators: list[MiniIndicatorSeries] = Field(default_factory=list)
    current_feedback: CurrentFeedback | None = None


class SimilarResponse(BaseModel):
    """Response payload for POST /api/similar."""

    query_symbol: str
    query_timeframe: Timeframe
    query_window_end: str
    candle_weight: float
    indicator_weight: float
    active_indicator_labels: list[str] = Field(default_factory=list)
    matches: list[SimilarMatch]
    compute_ms: float


class PreferenceCluster(BaseModel):
    """Single discovered preference cluster in the user's taste profile."""

    id: str
    label: str
    size: int
    top_factors: list[str] = Field(default_factory=list)
    example_symbols: list[str] = Field(default_factory=list)


class FactorBelief(BaseModel):
    """Online belief for one structural chart factor."""

    factor: str
    label: str
    weight: float = Field(ge=-1.0, le=1.0)
    uncertainty: float = Field(ge=0.0, le=1.0)
    status: FactorStatus


class TasteProfile(BaseModel):
    """Summary of learned user preferences and exploration state."""

    total_likes: int
    total_dislikes: int
    learning_stage: LearningStage
    summary: str
    clusters: list[PreferenceCluster] = Field(default_factory=list)
    factor_beliefs: list[FactorBelief] = Field(default_factory=list)


class FeedbackCreateRequest(BaseModel):
    """Request payload for saving a Like or Dislike chart snapshot."""

    symbol: str
    timeframe: Timeframe = "1D"
    action: FeedbackAction
    active_indicators: list[IndicatorConfig] = Field(default_factory=list)
    window_end: str | None = None


class FeedbackSnapshot(BaseModel):
    """Frozen chart snapshot captured at the exact moment of feedback."""

    id: str
    symbol: str
    name: str
    sector: str
    asset_type: AssetType = "stock"
    timeframe: Timeframe
    action: FeedbackAction
    window_end: str
    last_close: float
    change_pct: float = 0.0
    active_indicators: list[IndicatorConfig] = Field(default_factory=list)
    ohlcv_snapshot: list[CandleBar] = Field(default_factory=list)
    indicator_snapshot: list[MiniIndicatorSeries] = Field(default_factory=list)
    feature_vector: list[float] = Field(default_factory=list)
    factor_scores: dict[str, float] = Field(default_factory=dict)
    created_at: str


class FeedbackCreateResponse(BaseModel):
    """Response payload for POST /api/feedback."""

    snapshot: FeedbackSnapshot
    taste_profile: TasteProfile


class FeedbackListResponse(BaseModel):
    """Response payload for GET /api/feedback."""

    items: list[FeedbackSnapshot]
    total: int
    likes: int
    dislikes: int


class FeedbackDeleteResponse(BaseModel):
    """Response payload for DELETE /api/feedback/{id}."""

    deleted: bool
    id: str
    taste_profile: TasteProfile


class ForYouItem(BaseModel):
    """Single personalized setup recommendation in the For You feed."""

    symbol: str
    name: str
    sector: str
    asset_type: AssetType
    timeframe: Timeframe
    window_end: str
    affinity_score: float = Field(ge=0.0, le=100.0)
    recommendation_type: RecommendationType
    cluster_id: str | None = None
    cluster_label: str | None = None
    probe_hypothesis: str | None = None
    explanation: str
    reasons: list[str] = Field(default_factory=list)
    factor_scores: dict[str, float] = Field(default_factory=dict)
    last_close: float
    change_pct: float
    near_52w_high_pct: float
    mini_candles: list[CandleBar] = Field(default_factory=list)
    mini_indicators: list[MiniIndicatorSeries] = Field(default_factory=list)
    current_feedback: CurrentFeedback | None = None


class ForYouResponse(BaseModel):
    """Response payload for GET/POST /api/for-you and /api/feed."""

    timeframe: Timeframe
    mode: ForYouMode
    items: list[ForYouItem]
    total_eligible: int = 0
    offset: int = 0
    has_more: bool = False
    taste_profile: TasteProfile
    compute_ms: float


class ForYouRequest(BaseModel):
    """Stateless request payload for POST /api/for-you and POST /api/feed."""

    timeframe: Timeframe = "1D"
    mode: ForYouMode = "all"
    limit: int = Field(default=24, ge=1, le=600)
    offset: int = Field(default=0, ge=0)
    feedback_snapshots: list[FeedbackSnapshot] = Field(default_factory=list)


class TasteProfileRequest(BaseModel):
    """Stateless request payload for POST /api/taste-profile."""

    feedback_snapshots: list[FeedbackSnapshot] = Field(default_factory=list)


class ChartLayout(BaseModel):
    """Persisted user chart layout configuration."""

    id: str
    name: str
    is_default: bool = False
    timeframe: Timeframe = "1D"
    indicators: list[IndicatorConfig] = Field(default_factory=list)
    chart_options: dict[str, Any] = Field(default_factory=dict)
    created_at: str
    updated_at: str


class LayoutCreateRequest(BaseModel):
    """Request payload for creating a saved chart layout."""

    name: str = Field(min_length=1, max_length=80)
    is_default: bool = False
    timeframe: Timeframe = "1D"
    indicators: list[IndicatorConfig] = Field(default_factory=list)
    chart_options: dict[str, Any] = Field(default_factory=dict)


class LayoutUpdateRequest(BaseModel):
    """Request payload for updating a saved chart layout."""

    name: str | None = Field(default=None, min_length=1, max_length=80)
    is_default: bool | None = None
    timeframe: Timeframe | None = None
    indicators: list[IndicatorConfig] | None = None
    chart_options: dict[str, Any] | None = None


class LayoutListResponse(BaseModel):
    """Response payload for GET /api/layouts."""

    items: list[ChartLayout]


class LayoutDeleteResponse(BaseModel):
    """Response payload for DELETE /api/layouts/{id}."""

    deleted: bool
    id: str


class WatchlistItem(BaseModel):
    """Persisted user watchlist stock or index entry."""

    symbol: str
    name: str
    sector: str
    asset_type: AssetType = "stock"
    timeframe: Timeframe = "1D"
    last_close: float = 0.0
    change_pct: float = 0.0
    created_at: str


class WatchlistAddRequest(BaseModel):
    """Request payload for adding or updating a symbol in the watchlist."""

    symbol: str = Field(min_length=1, max_length=32)
    name: str | None = Field(default=None, max_length=160)
    sector: str | None = Field(default=None, max_length=120)
    asset_type: AssetType | None = None
    timeframe: Timeframe = "1D"
    last_close: float | None = None
    change_pct: float | None = None


class WatchlistListResponse(BaseModel):
    """Response payload for GET /api/watchlist."""

    items: list[WatchlistItem]


class WatchlistDeleteResponse(BaseModel):
    """Response payload for DELETE /api/watchlist/{symbol}."""

    deleted: bool
    symbol: str


class RefreshBhavcopyResponse(BaseModel):
    """Response payload for POST /api/data/refresh-bhavcopy."""

    status: Literal["ok", "partial", "error"]
    updated_symbols: int
    latest_date: str | None = None
    message: str
    synced_at: str


class FinancialStatementRow(BaseModel):
    """Single row in an annual consolidated or standalone financial statement table."""

    key: str
    label: str
    values: list[float | None] = Field(default_factory=list)
    format: StatementFormat = "cr"
    emphasis: StatementEmphasis = "normal"


class FinancialStatementTable(BaseModel):
    """Structured multi-year financial statement table (P&L, Balance Sheet, or Cash Flow)."""

    basis: StatementBasis = "consolidated"
    unit: str = "₹ Cr"
    years: list[str] = Field(default_factory=list)
    rows: list[FinancialStatementRow] = Field(default_factory=list)


class FinancialStatementsRecord(BaseModel):
    """Consolidated (or standalone) 5-year P&L, Balance Sheet, and Cash Flow bundle for one stock."""

    symbol: str
    basis: StatementBasis = "consolidated"
    unit: str = "₹ Cr"
    profit_loss: FinancialStatementTable | None = None
    balance_sheet: FinancialStatementTable | None = None
    cash_flow: FinancialStatementTable | None = None
    source: FinancialSource = "screener"
    updated_at: str | None = None


class FinancialsBundleResponse(BaseModel):
    """Response payload for GET /api/financials and static financials.json."""

    version: int = 1
    generated_at: str
    financials_last_sync: str | None = None
    count: int
    items: dict[str, FinancialStatementsRecord] = Field(default_factory=dict)


class FundamentalRecord(BaseModel):
    """Normalized company overview and key fundamental metrics for one NSE symbol."""

    symbol: str
    name: str
    instrument_type: InstrumentType = "equity"
    sector: str
    industry: str | None = None
    summary: str | None = None
    headquarters: str | None = None
    website: str | None = None
    market_cap_cr: float | None = None
    pe_ratio: float | None = None
    pb_ratio: float | None = None
    roe_pct: float | None = None
    debt_to_equity: float | None = None
    dividend_yield_pct: float | None = None
    eps_ttm: float | None = None
    profit_margin_pct: float | None = None
    roce_pct: float | None = None
    operating_margin_pct: float | None = None
    book_value: float | None = None
    sales_cagr_3y_pct: float | None = None
    source: FundamentalSource = "metadata_only"
    updated_at: str | None = None
    price_adjusted_date: str | None = None
    statements: FinancialStatementsRecord | None = None


class FundamentalsBundleResponse(BaseModel):
    """Response payload for GET /api/fundamentals and static fundamentals.json."""

    version: int = 1
    generated_at: str
    fundamentals_last_sync: str | None = None
    count: int
    items: dict[str, FundamentalRecord] = Field(default_factory=dict)
