export type Timeframe = '1H' | '1D' | '1W';
export type AssetType = 'index' | 'stock';
export type FeedbackAction = 'like' | 'dislike';
export type IndicatorType = 'sma' | 'ema' | 'volume' | 'rsi' | 'macd' | 'bb';
export type IndicatorPane = 'main' | 'volume' | 'rsi' | 'macd';
export type RecommendationType = 'exploit' | 'explore' | 'cold_start';
export type ForYouMode = 'all' | 'exploit' | 'explore';
export type LearningStage = 'cold_start' | 'warming_up' | 'personalized' | 'multi_modal';
export type FactorStatus = 'liked' | 'disliked' | 'exploring' | 'neutral';
export type InstrumentType = 'equity' | 'reit' | 'etf' | 'index';
export type FundamentalSource =
  | 'yfinance'
  | 'yfinance_bo'
  | 'nse_index_archive'
  | 'screener'
  | 'hybrid'
  | 'metadata_only';
export type FinancialStatementFormat = 'cr' | 'pct' | 'eps' | 'ratio';
export type FinancialStatementEmphasis = 'normal' | 'subtotal' | 'total';
export type FinancialStatementBasis = 'consolidated' | 'standalone';
export type FinancialStatementsSource = 'screener' | 'yfinance' | 'none';

export interface IndicatorConfig {
  id?: string;
  type: IndicatorType;
  params: Record<string, number | string>;
  visible?: boolean;
  color?: string;
  label?: string;
}

export interface CandleBar {
  time: number | string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

export interface IndicatorPoint {
  time: number | string;
  value: number | null;
}

export interface VolumePoint {
  time: number | string;
  value: number | null;
  color?: string | null;
}

export interface IndicatorSeries {
  id: string;
  type: IndicatorType;
  label: string;
  pane: IndicatorPane;
  params: Record<string, number | string>;
  color?: string | null;
  lines: Record<string, IndicatorPoint[]>;
  histogram: VolumePoint[];
}

export interface MiniIndicatorSeries {
  id: string;
  type: IndicatorType;
  label: string;
  pane: IndicatorPane;
  color?: string | null;
  values: Array<number | null>;
  extra_lines: Record<string, Array<number | null>>;
  latest_value?: number | null;
}

export interface CurrentFeedback {
  id: string;
  action: FeedbackAction;
  created_at: string;
}

export interface HealthResponse {
  status: 'ok' | 'degraded' | 'warming';
  universe_size: number;
  stocks_loaded: number;
  indices_loaded: string[];
  latest_date: string | null;
  timeframes_available: Timeframe[];
  bhavcopy_last_sync: string | null;
  fundamentals_last_sync?: string | null;
  cache_ready: boolean;
}

export interface UniverseItem {
  symbol: string;
  name: string;
  sector: string;
  industry?: string | null;
  asset_type: AssetType;
  last_close: number;
  change_pct: number;
  near_52w_high_pct: number;
  high_52w?: number;
  low_52w?: number;
}

export interface UniverseResponse {
  items: UniverseItem[];
  total: number;
  sectors: string[];
}

export interface ChartStats {
  last_close: number;
  prev_close: number;
  change: number;
  change_pct: number;
  high_52w: number;
  low_52w: number;
  near_52w_high_pct: number;
  volume: number;
  avg_volume_20: number;
  rel_volume: number;
}

export interface ChartResponse {
  symbol: string;
  name: string;
  sector: string;
  industry?: string | null;
  asset_type: AssetType;
  timeframe: Timeframe;
  window_end: string;
  candles: CandleBar[];
  active_indicators: IndicatorConfig[];
  indicators: IndicatorSeries[];
  stats: ChartStats;
  current_feedback: CurrentFeedback | null;
}

export interface SimilarRequest {
  symbol: string;
  timeframe: Timeframe;
  active_indicators: IndicatorConfig[];
  window_end?: string | null;
  limit?: number;
}

export interface SimilarMatch {
  symbol: string;
  name: string;
  sector: string;
  asset_type: AssetType;
  timeframe: Timeframe;
  window_end: string;
  similarity_score: number;
  candle_score: number;
  indicator_score?: number | null;
  is_fallback: boolean;
  fallback_reason?: string | null;
  reasons: string[];
  last_close: number;
  change_pct: number;
  near_52w_high_pct: number;
  mini_candles: CandleBar[];
  mini_indicators: MiniIndicatorSeries[];
  current_feedback: CurrentFeedback | null;
}

export interface SimilarResponse {
  query_symbol: string;
  query_timeframe: Timeframe;
  query_window_end: string;
  candle_weight: number;
  indicator_weight: number;
  active_indicator_labels: string[];
  matches: SimilarMatch[];
  compute_ms: number;
}

export interface PreferenceCluster {
  id: string;
  label: string;
  size: number;
  top_factors: string[];
  example_symbols: string[];
}

export interface FactorBelief {
  factor: string;
  label: string;
  weight: number;
  uncertainty: number;
  status: FactorStatus;
}

export interface TasteProfile {
  total_likes: number;
  total_dislikes: number;
  learning_stage: LearningStage;
  summary: string;
  clusters: PreferenceCluster[];
  factor_beliefs: FactorBelief[];
}

export interface FeedbackCreateRequest {
  symbol: string;
  timeframe: Timeframe;
  action: FeedbackAction;
  active_indicators: IndicatorConfig[];
  window_end?: string | null;
}

export interface FeedbackSnapshot {
  id: string;
  symbol: string;
  name: string;
  sector: string;
  asset_type: AssetType;
  timeframe: Timeframe;
  action: FeedbackAction;
  window_end: string;
  last_close: number;
  change_pct: number;
  active_indicators: IndicatorConfig[];
  ohlcv_snapshot: CandleBar[];
  indicator_snapshot: MiniIndicatorSeries[];
  feature_vector: number[];
  factor_scores: Record<string, number>;
  created_at: string;
}

export interface FeedbackCreateResponse {
  snapshot: FeedbackSnapshot;
  taste_profile: TasteProfile;
}

export interface FeedbackListResponse {
  items: FeedbackSnapshot[];
  total: number;
  likes: number;
  dislikes: number;
}

export interface FeedbackDeleteResponse {
  deleted: boolean;
  id: string;
  taste_profile: TasteProfile;
}

export interface ForYouItem {
  symbol: string;
  name: string;
  sector: string;
  asset_type: AssetType;
  timeframe: Timeframe;
  window_end: string;
  affinity_score: number;
  recommendation_type: RecommendationType;
  cluster_id?: string | null;
  cluster_label?: string | null;
  probe_hypothesis?: string | null;
  explanation: string;
  reasons: string[];
  factor_scores: Record<string, number>;
  last_close: number;
  change_pct: number;
  near_52w_high_pct: number;
  mini_candles: CandleBar[];
  mini_indicators: MiniIndicatorSeries[];
  current_feedback: CurrentFeedback | null;
}

export interface ForYouResponse {
  timeframe: Timeframe;
  mode: ForYouMode;
  items: ForYouItem[];
  taste_profile: TasteProfile;
  compute_ms: number;
  total_eligible?: number;
  offset?: number;
  has_more?: boolean;
}

export interface ChartLayout {
  id: string;
  name: string;
  is_default: boolean;
  timeframe: Timeframe;
  indicators: IndicatorConfig[];
  chart_options: Record<string, unknown>;
  created_at: string;
  updated_at: string;
}

export interface LayoutCreateRequest {
  name: string;
  is_default?: boolean;
  timeframe: Timeframe;
  indicators: IndicatorConfig[];
  chart_options?: Record<string, unknown>;
}

export interface LayoutUpdateRequest {
  name?: string;
  is_default?: boolean;
  timeframe?: Timeframe;
  indicators?: IndicatorConfig[];
  chart_options?: Record<string, unknown>;
}

export interface LayoutListResponse {
  items: ChartLayout[];
}

export interface LayoutDeleteResponse {
  deleted: boolean;
  id: string;
}

export interface WatchlistItem {
  symbol: string;
  name: string;
  sector: string;
  asset_type: AssetType;
  timeframe: Timeframe;
  last_close: number;
  change_pct: number;
  created_at: string;
}

export interface WatchlistAddRequest {
  symbol: string;
  name?: string;
  sector?: string;
  asset_type?: AssetType;
  timeframe?: Timeframe;
  last_close?: number;
  change_pct?: number;
}

export interface WatchlistListResponse {
  items: WatchlistItem[];
}

export interface WatchlistDeleteResponse {
  deleted: boolean;
  symbol: string;
}

export interface RefreshBhavcopyResponse {
  status: 'ok' | 'partial' | 'error';
  updated_symbols: number;
  latest_date: string | null;
  message: string;
  synced_at: string;
}

export interface FinancialStatementRow {
  key: string;
  label: string;
  values: Array<number | null>;
  format?: FinancialStatementFormat;
  emphasis?: FinancialStatementEmphasis;
}

export interface FinancialStatementTable {
  basis: FinancialStatementBasis;
  unit: string;
  years: string[];
  rows: FinancialStatementRow[];
}

export interface FinancialStatementsRecord {
  symbol: string;
  basis: FinancialStatementBasis;
  unit: string;
  profit_loss: FinancialStatementTable | null;
  balance_sheet: FinancialStatementTable | null;
  cash_flow: FinancialStatementTable | null;
  source: FinancialStatementsSource;
  updated_at: string | null;
}

export interface FinancialsBundleResponse {
  version: number;
  generated_at: string;
  financials_last_sync: string | null;
  count: number;
  items: Record<string, FinancialStatementsRecord>;
}

export interface FundamentalRecord {
  symbol: string;
  name: string;
  instrument_type: InstrumentType;
  sector: string;
  industry: string | null;
  summary: string | null;
  headquarters: string | null;
  website: string | null;
  market_cap_cr: number | null;
  pe_ratio: number | null;
  pb_ratio: number | null;
  roe_pct: number | null;
  roce_pct?: number | null;
  operating_margin_pct?: number | null;
  book_value?: number | null;
  sales_cagr_3y_pct?: number | null;
  debt_to_equity: number | null;
  dividend_yield_pct: number | null;
  eps_ttm: number | null;
  profit_margin_pct: number | null;
  statements?: FinancialStatementsRecord | null;
  source: FundamentalSource;
  updated_at: string | null;
  price_adjusted_date: string | null;
}

export interface FundamentalsBundleResponse {
  version: number;
  generated_at: string;
  fundamentals_last_sync: string | null;
  count: number;
  items: Record<string, FundamentalRecord>;
}
