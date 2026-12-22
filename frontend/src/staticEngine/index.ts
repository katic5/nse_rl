import type {
  ChartLayout,
  ChartResponse,
  FeedbackCreateRequest,
  FeedbackCreateResponse,
  FeedbackDeleteResponse,
  FeedbackListResponse,
  ForYouItem,
  ForYouMode,
  ForYouResponse,
  FinancialStatementsRecord,
  FinancialsBundleResponse,
  FundamentalRecord,
  FundamentalsBundleResponse,
  HealthResponse,
  IndicatorConfig,
  InstrumentType,
  LayoutCreateRequest,
  LayoutDeleteResponse,
  LayoutListResponse,
  LayoutUpdateRequest,
  RefreshBhavcopyResponse,
  SimilarRequest,
  SimilarResponse,
  Timeframe,
  UniverseResponse,
  WatchlistAddRequest,
  WatchlistDeleteResponse,
  WatchlistItem,
  WatchlistListResponse,
} from '../types/api';
import { normalizeIndicator } from '../lib/indicators';
import {
  clearStaticCaches,
  extractCandleBars,
  getCachedBootstrap,
  getCachedFeedBootstrap,
  getFinancialsBundle,
  getFinancialsForSymbol,
  getFundamentalsBundle,
  getFundamentalsBySymbol,
  getMetaBySymbol,
  hasPreloadedBootstrap,
  hasPreloadedFeedBootstrap,
  isConstrainedConnection,
  loadBootstrap,
  loadFeedBootstrap,
  loadMeta,
  loadTimeframeBundle,
  prefetchFeedBootstrap,
  prefetchFinancialsForSymbol,
  prefetchFundamentals,
  prefetchMeta,
  prefetchTimeframeBundle,
  resolveSymbolName,
  type StaticMetaJson,
  type StaticUniverseMeta,
} from './loader';
import {
  createStoredLayout,
  deleteStoredFeedback,
  deleteStoredLayout,
  deleteStoredWatchlistItem,
  loadStoredFeedback,
  loadStoredLayouts,
  loadStoredWatchlist,
  lookupCurrentFeedback,
  updateStoredLayout,
  upsertStoredFeedback,
  upsertStoredWatchlistItem,
} from './storage';
import {
  createCloudLayout,
  deleteCloudLayout,
  deleteCloudSnapshot,
  deleteCloudWatchlistItem,
  getCachedCloudSnapshots,
  isCloudSessionActive,
  listCloudLayoutsFresh,
  listCloudSnapshotsFresh,
  listCloudWatchlistFresh,
  lookupCloudFeedback,
  saveCloudSnapshot,
  saveCloudWatchlistItem,
  updateCloudLayout,
} from '../firebase/cloudSession';

const SNAPSHOT_BARS = 60;
const FEED_BOOTSTRAP_MAX_LIMIT = 24;

function roundDec(value: number, digits: number): number {
  const factor = 10 ** digits;
  return Math.round(value * factor) / factor;
}

function buildQuickIndexStripFromMeta(meta: StaticMetaJson): UniverseResponse {
  const bySymbol = new Map<string, StaticUniverseMeta>();
  for (const item of meta.universe) {
    bySymbol.set(item.symbol, item);
  }
  const selected: StaticUniverseMeta[] = [];
  const seen = new Set<string>();
  for (const sym of meta.index_strip_symbols ?? []) {
    const found = bySymbol.get(sym);
    if (found && !seen.has(sym)) {
      selected.push(found);
      seen.add(sym);
    }
  }
  for (const item of meta.universe) {
    if (!seen.has(item.symbol) && (item.asset_type === 'index' || item.symbol === 'GOLDBEES')) {
      selected.push(item);
      seen.add(item.symbol);
    }
  }
  return {
    items: selected,
    total: selected.length,
    sectors: meta.sectors,
  };
}

function inferInstrumentType(meta: StaticUniverseMeta): InstrumentType {
  if (meta.asset_type === 'index') return 'index';
  const sym = meta.symbol.trim().toUpperCase();
  if (sym === 'GOLDBEES' || (meta.sector || '').trim().toLowerCase() === 'gold etf') {
    return 'etf';
  }
  if (/\breit\b|real estate(?: investment)? trust/i.test(meta.name)) {
    return 'reit';
  }
  return 'equity';
}

function buildMetadataOnlyFundamental(meta: StaticUniverseMeta): FundamentalRecord {
  return {
    symbol: meta.symbol,
    name: meta.name,
    instrument_type: inferInstrumentType(meta),
    sector: meta.sector,
    industry: meta.industry ?? null,
    summary: null,
    headquarters: null,
    website: null,
    market_cap_cr: null,
    pe_ratio: null,
    pb_ratio: null,
    roe_pct: null,
    roce_pct: null,
    operating_margin_pct: null,
    book_value: null,
    sales_cagr_3y_pct: null,
    debt_to_equity: null,
    dividend_yield_pct: null,
    eps_ttm: null,
    profit_margin_pct: null,
    source: 'metadata_only',
    updated_at: null,
    price_adjusted_date: null,
  };
}

export const staticApi = {
  async getHealth(): Promise<HealthResponse> {
    if (getCachedBootstrap() || hasPreloadedBootstrap()) {
      const bootstrap = await loadBootstrap();
      if (bootstrap?.health) {
        return bootstrap.health;
      }
    }
    if (getCachedFeedBootstrap() || hasPreloadedFeedBootstrap()) {
      const feedBootstrap = await loadFeedBootstrap();
      if (feedBootstrap?.health) {
        return feedBootstrap.health;
      }
    }
    const meta = await loadMeta();
    return meta.health;
  },

  async getQuickUniverse(): Promise<UniverseResponse> {
    if (getCachedBootstrap() || hasPreloadedBootstrap()) {
      const bootstrap = await loadBootstrap();
      if (bootstrap?.index_strip && bootstrap.index_strip.length > 0) {
        return {
          items: bootstrap.index_strip,
          total: bootstrap.index_strip.length,
          sectors: [],
        };
      }
    }
    if (getCachedFeedBootstrap() || hasPreloadedFeedBootstrap()) {
      const feedBootstrap = await loadFeedBootstrap();
      if (feedBootstrap?.index_strip && feedBootstrap.index_strip.length > 0) {
        return {
          items: feedBootstrap.index_strip,
          total: feedBootstrap.index_strip.length,
          sectors: [],
        };
      }
    }
    const meta = await loadMeta();
    return buildQuickIndexStripFromMeta(meta);
  },

  prefetchBackgroundData(tf: Timeframe = '1D'): void {
    void prefetchMeta();
    void prefetchFeedBootstrap();
    if (!isConstrainedConnection()) {
      void prefetchTimeframeBundle(tf);
    }
  },

  async getUniverse(params?: {
    q?: string;
    sector?: string;
    asset_type?: string;
    limit?: number;
  }): Promise<UniverseResponse> {
    const meta = await loadMeta();
    let items = meta.universe;

    if (params?.asset_type) {
      items = items.filter((i) => i.asset_type === params.asset_type);
    }
    if (params?.sector) {
      const sec = params.sector.trim().toLowerCase();
      items = items.filter((i) => i.sector.toLowerCase() === sec);
    }
    if (params?.q) {
      const q = params.q.trim().toLowerCase();
      items = items.filter(
        (i) =>
          i.symbol.toLowerCase().includes(q) ||
          i.name.toLowerCase().includes(q) ||
          i.sector.toLowerCase().includes(q),
      );
    }

    const total = items.length;
    if (params?.limit && params.limit > 0) {
      items = items.slice(0, params.limit);
    }
    return { items, total, sectors: meta.sectors };
  },

  async getChart(
    symbol: string,
    timeframe: Timeframe,
    indicators: IndicatorConfig[],
    bars = 180,
  ): Promise<ChartResponse> {
    const canonical = resolveSymbolName(symbol);
    const active = indicators
      .filter((i) => i.visible !== false)
      .map((i, k) => normalizeIndicator(i, k));

    if (canonical === 'NIFTY 50' && timeframe === '1D' && active.length === 0 && bars === 180) {
      const bootstrap = await loadBootstrap();
      const dc = bootstrap?.default_chart;
      if (dc && dc.symbol === canonical && dc.timeframe === timeframe) {
        return {
          ...dc,
          current_feedback: isCloudSessionActive()
            ? lookupCloudFeedback(dc.symbol, dc.timeframe, dc.window_end)
            : lookupCurrentFeedback(dc.symbol, dc.timeframe, dc.window_end),
        };
      }
    }

    const [bundle, metaMap, { buildChartIndicators, buildChartStats }] = await Promise.all([
      loadTimeframeBundle(timeframe),
      getMetaBySymbol(),
      import('./indicators'),
    ]);
    const idx = bundle.symbolToIdx.get(canonical);
    if (idx === undefined) {
      throw new Error(`No ${timeframe} candles available for '${symbol}'.`);
    }
    const entry = bundle.entries[idx];

    return {
      symbol: entry.symbol,
      name: entry.name,
      sector: entry.sector,
      industry: entry.industry,
      asset_type: entry.assetType,
      timeframe,
      window_end: entry.windowEnd,
      candles: extractCandleBars(entry, bars),
      active_indicators: active,
      indicators: buildChartIndicators(entry, active, bars),
      stats: buildChartStats(entry, timeframe, metaMap.get(entry.symbol)),
      current_feedback: isCloudSessionActive()
        ? lookupCloudFeedback(entry.symbol, timeframe, entry.windowEnd)
        : lookupCurrentFeedback(entry.symbol, timeframe, entry.windowEnd),
    };
  },

  async findSimilar(payload: SimilarRequest): Promise<SimilarResponse> {
    const canonical = resolveSymbolName(payload.symbol);
    const visibleIndicators = (payload.active_indicators ?? []).filter(
      (i) => i.visible !== false,
    );
    const limit = payload.limit ?? 12;

    if (
      canonical === 'NIFTY 50' &&
      payload.timeframe === '1D' &&
      visibleIndicators.length === 0 &&
      limit <= 12
    ) {
      const bootstrap = await loadBootstrap();
      const ds = bootstrap?.default_similar;
      if (ds && ds.query_symbol === canonical && ds.query_timeframe === payload.timeframe) {
        const cloudActive = isCloudSessionActive();
        return {
          ...ds,
          matches: ds.matches.slice(0, Math.max(0, limit)).map((m) => ({
            ...m,
            current_feedback: cloudActive
              ? lookupCloudFeedback(m.symbol, m.timeframe, m.window_end)
              : lookupCurrentFeedback(m.symbol, m.timeframe, m.window_end),
          })),
        };
      }
    }

    const [bundle, { runStaticSimilar }] = await Promise.all([
      loadTimeframeBundle(payload.timeframe),
      import('./similarity'),
    ]);
    return runStaticSimilar(bundle, canonical, payload);
  },

  async createFeedback(payload: FeedbackCreateRequest): Promise<FeedbackCreateResponse> {
    const canonical = resolveSymbolName(payload.symbol);
    const [bundle, { computeTasteProfile }, { buildMiniIndicators }] = await Promise.all([
      loadTimeframeBundle(payload.timeframe),
      import('./recommender'),
      import('./indicators'),
    ]);
    const idx = bundle.symbolToIdx.get(canonical);
    if (idx === undefined) {
      throw new Error(`Symbol '${payload.symbol}' not found on timeframe '${payload.timeframe}'.`);
    }
    const entry = bundle.entries[idx];
    const active = payload.active_indicators
      .filter((i) => i.visible !== false)
      .map((i, k) => normalizeIndicator(i, k));

    const snapshotBase = {
      symbol: entry.symbol,
      name: entry.name,
      sector: entry.sector,
      asset_type: entry.assetType,
      timeframe: payload.timeframe,
      action: payload.action,
      window_end: entry.windowEnd,
      last_close: roundDec(entry.lastClose, 4),
      change_pct: roundDec(entry.changePct, 3),
      active_indicators: active,
      ohlcv_snapshot: extractCandleBars(entry, SNAPSHOT_BARS),
      indicator_snapshot: buildMiniIndicators(entry, active, SNAPSHOT_BARS),
      feature_vector: Array.from(entry.baseVector, (v) => roundDec(v, 6)),
      factor_scores: { ...entry.factorScores },
    };

    if (isCloudSessionActive()) {
      const saved = await saveCloudSnapshot({
        ...snapshotBase,
        id: '',
        created_at: new Date().toISOString().replace(/\.\d{3}Z$/, 'Z'),
      });
      return {
        snapshot: saved,
        taste_profile: computeTasteProfile(getCachedCloudSnapshots()),
      };
    }

    const saved = upsertStoredFeedback(snapshotBase);
    const all = loadStoredFeedback();
    return {
      snapshot: saved,
      taste_profile: computeTasteProfile(all),
    };
  },

  async listFeedback(): Promise<FeedbackListResponse> {
    const items = isCloudSessionActive() ? await listCloudSnapshotsFresh() : loadStoredFeedback();
    const likes = items.filter((i) => i.action === 'like').length;
    return {
      items,
      total: items.length,
      likes,
      dislikes: items.length - likes,
    };
  },

  async deleteFeedback(id: string): Promise<FeedbackDeleteResponse> {
    const { computeTasteProfile } = await import('./recommender');
    if (isCloudSessionActive()) {
      const deleted = await deleteCloudSnapshot(id);
      const remaining = getCachedCloudSnapshots();
      return {
        deleted,
        id,
        taste_profile: computeTasteProfile(remaining),
      };
    }
    const deleted = deleteStoredFeedback(id);
    const remaining = loadStoredFeedback();
    return {
      deleted,
      id,
      taste_profile: computeTasteProfile(remaining),
    };
  },

  async getForYou(
    timeframe: Timeframe,
    mode: ForYouMode = 'all',
    limit = 24,
    offset = 0,
  ): Promise<ForYouResponse> {
    const snapshots = isCloudSessionActive() ? getCachedCloudSnapshots() : loadStoredFeedback();
    if (
      timeframe === '1D' &&
      mode === 'all' &&
      offset === 0 &&
      limit <= FEED_BOOTSTRAP_MAX_LIMIT &&
      snapshots.length === 0
    ) {
      const feedBootstrap = await loadFeedBootstrap();
      const feed = feedBootstrap?.feed;
      if (feed && feed.timeframe === '1D' && Array.isArray(feed.items) && feed.items.length > 0) {
        const sliced = feed.items.slice(0, Math.max(1, Math.floor(limit)));
        const totalEligible = feed.total_eligible ?? feed.items.length;
        return {
          ...feed,
          mode,
          offset: 0,
          items: sliced,
          total_eligible: totalEligible,
          has_more: sliced.length < totalEligible,
        };
      }
    }

    const [bundle, { runStaticForYou }] = await Promise.all([
      loadTimeframeBundle(timeframe),
      import('./recommender'),
    ]);
    return runStaticForYou(bundle, snapshots, mode, limit, offset);
  },

  async getFeedItem(
    symbol: string,
    timeframe: Timeframe,
    template?: Partial<ForYouItem> | null,
  ): Promise<ForYouItem | null> {
    const canonical = resolveSymbolName(symbol);
    const snapshots = isCloudSessionActive() ? getCachedCloudSnapshots() : loadStoredFeedback();
    if (timeframe === '1D' && !template && snapshots.length === 0) {
      const cachedFeed = getCachedFeedBootstrap()?.feed;
      const found = cachedFeed?.items.find((item) => item.symbol === canonical);
      if (found) {
        return found;
      }
    }

    const [bundle, { buildStaticFeedItemForSymbol }] = await Promise.all([
      loadTimeframeBundle(timeframe),
      import('./recommender'),
    ]);
    return buildStaticFeedItemForSymbol(bundle, canonical, snapshots, template);
  },

  async listLayouts(): Promise<LayoutListResponse> {
    if (isCloudSessionActive()) {
      return { items: await listCloudLayoutsFresh() };
    }
    return { items: loadStoredLayouts() };
  },

  async createLayout(payload: LayoutCreateRequest): Promise<ChartLayout> {
    if (isCloudSessionActive()) {
      return createCloudLayout(payload);
    }
    return createStoredLayout(payload);
  },

  async updateLayout(id: string, payload: LayoutUpdateRequest): Promise<ChartLayout> {
    const updated = isCloudSessionActive()
      ? await updateCloudLayout(id, payload)
      : updateStoredLayout(id, payload);
    if (!updated) {
      throw new Error(`Layout '${id}' not found.`);
    }
    return updated;
  },

  async deleteLayout(id: string): Promise<LayoutDeleteResponse> {
    if (isCloudSessionActive()) {
      return { deleted: await deleteCloudLayout(id), id };
    }
    return { deleted: deleteStoredLayout(id), id };
  },

  async listWatchlist(): Promise<WatchlistListResponse> {
    const rawItems = isCloudSessionActive()
      ? await listCloudWatchlistFresh()
      : loadStoredWatchlist();
    if (rawItems.length === 0) {
      return { items: [] };
    }
    try {
      const metaMap = await getMetaBySymbol();
      const items = rawItems.map((item) => {
        const meta = metaMap.get(item.symbol);
        if (!meta) return item;
        return {
          ...item,
          name: meta.name || item.name,
          sector: meta.sector || item.sector,
          asset_type: meta.asset_type || item.asset_type,
          last_close: meta.last_close,
          change_pct: meta.change_pct,
        };
      });
      return { items };
    } catch {
      return { items: rawItems };
    }
  },

  async addToWatchlist(payload: WatchlistAddRequest): Promise<WatchlistItem> {
    const canonical = resolveSymbolName(payload.symbol);
    let enriched: WatchlistAddRequest = { ...payload, symbol: canonical };
    try {
      const metaMap = await getMetaBySymbol();
      const meta = metaMap.get(canonical);
      if (meta) {
        enriched = {
          symbol: canonical,
          name: meta.name,
          sector: meta.sector,
          asset_type: meta.asset_type,
          timeframe: payload.timeframe ?? '1D',
          last_close: meta.last_close,
          change_pct: meta.change_pct,
        };
      }
    } catch {
      // keep caller-provided fields
    }
    if (isCloudSessionActive()) {
      return saveCloudWatchlistItem(enriched);
    }
    return upsertStoredWatchlistItem(enriched);
  },

  async removeFromWatchlist(symbol: string): Promise<WatchlistDeleteResponse> {
    const canonical = resolveSymbolName(symbol);
    if (isCloudSessionActive()) {
      return { deleted: await deleteCloudWatchlistItem(canonical), symbol: canonical };
    }
    return { deleted: deleteStoredWatchlistItem(canonical), symbol: canonical };
  },

  async getAllFundamentals(): Promise<FundamentalsBundleResponse> {
    return getFundamentalsBundle();
  },

  async getFundamentals(symbol: string): Promise<FundamentalRecord> {
    const canonical = resolveSymbolName(symbol);
    const bySymbol = await getFundamentalsBySymbol();
    const existing = bySymbol.get(canonical);
    if (existing) {
      return existing;
    }

    const metaMap = await getMetaBySymbol();
    const meta = metaMap.get(canonical);
    if (meta) {
      return buildMetadataOnlyFundamental(meta);
    }

    throw new Error(`No fundamentals available for '${symbol}'.`);
  },

  async getAllFinancials(): Promise<FinancialsBundleResponse> {
    return getFinancialsBundle();
  },

  async getFinancials(symbol: string): Promise<FinancialStatementsRecord | null> {
    return getFinancialsForSymbol(symbol);
  },

  async getFinancialsForSymbol(symbol: string): Promise<FinancialStatementsRecord | null> {
    return getFinancialsForSymbol(symbol);
  },

  prefetchFinancialsForSymbol(symbol: string): void {
    void prefetchFinancialsForSymbol(symbol);
  },

  prefetchFundamentals(): void {
    void prefetchFundamentals();
  },

  async refreshBhavcopy(): Promise<RefreshBhavcopyResponse> {
    const meta = await loadMeta();
    const latest = meta.health.latest_date;
    const dateNote = latest ? ` Latest market date: ${latest}.` : '';
    return {
      status: 'ok',
      updated_symbols: 0,
      latest_date: latest,
      message: `Static GitHub Pages builds refresh automatically every weekday via GitHub Actions.${dateNote}`,
      synced_at: meta.health.bhavcopy_last_sync ?? meta.generated_at,
    };
  },
};

export function staticGetFinancialsForSymbol(
  symbol: string,
): Promise<FinancialStatementsRecord | null> {
  return getFinancialsForSymbol(symbol);
}

export function staticPrefetchFinancialsForSymbol(symbol: string): void {
  void prefetchFinancialsForSymbol(symbol);
}

export function staticPrefetchFundamentals(): void {
  void prefetchFundamentals();
}

export { clearStaticCaches };
