import type {
  ChartLayout,
  ChartResponse,
  FeedbackCreateRequest,
  FeedbackCreateResponse,
  FeedbackDeleteResponse,
  FeedbackListResponse,
  FeedbackSnapshot,
  ForYouItem,
  ForYouMode,
  ForYouResponse,
  FinancialStatementsRecord,
  FinancialsBundleResponse,
  FundamentalRecord,
  FundamentalsBundleResponse,
  HealthResponse,
  IndicatorConfig,
  LayoutCreateRequest,
  LayoutDeleteResponse,
  LayoutListResponse,
  LayoutUpdateRequest,
  RefreshBhavcopyResponse,
  SimilarRequest,
  SimilarResponse,
  TasteProfile,
  Timeframe,
  UniverseResponse,
  WatchlistAddRequest,
  WatchlistDeleteResponse,
  WatchlistItem,
  WatchlistListResponse,
} from '../types/api';
import { staticApi } from '../staticEngine';
import { resolveSymbolName } from '../staticEngine/loader';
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

const API_BASE = '/api';
const IS_STATIC_MODE = import.meta.env.VITE_STATIC_MODE === 'true';

function normalizeWatchlistSymbol(raw: string): string {
  const collapsed = raw.trim().replace(/\s+/g, ' ');
  if (!collapsed) return '';
  return resolveSymbolName(collapsed);
}

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers ?? {}),
    },
  });

  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const payload = (await res.json()) as { detail?: string };
      if (payload.detail) {
        detail =
          typeof payload.detail === 'string' ? payload.detail : JSON.stringify(payload.detail);
      }
    } catch {
      // keep fallback detail
    }
    throw new ApiError(res.status, detail);
  }

  return (await res.json()) as T;
}

export const api = {
  getHealth(signal?: AbortSignal): Promise<HealthResponse> {
    if (IS_STATIC_MODE) return staticApi.getHealth();
    return request<HealthResponse>('/health', { signal });
  },

  getQuickUniverse(signal?: AbortSignal): Promise<UniverseResponse> {
    if (IS_STATIC_MODE) return staticApi.getQuickUniverse();
    return this.getUniverse({ asset_type: 'index', limit: 40 }, signal);
  },

  prefetchBackgroundData(timeframe?: Timeframe): void {
    if (IS_STATIC_MODE) {
      staticApi.prefetchBackgroundData(timeframe);
    }
  },

  getUniverse(
    params?: { q?: string; sector?: string; asset_type?: string; limit?: number },
    signal?: AbortSignal,
  ): Promise<UniverseResponse> {
    if (IS_STATIC_MODE) return staticApi.getUniverse(params);
    const query = new URLSearchParams();
    if (params?.q) query.set('q', params.q);
    if (params?.sector) query.set('sector', params.sector);
    if (params?.asset_type) query.set('asset_type', params.asset_type);
    if (params?.limit) query.set('limit', String(params.limit));
    const qs = query.toString();
    return request<UniverseResponse>(`/universe${qs ? `?${qs}` : ''}`, { signal });
  },

  async getChart(
    symbol: string,
    timeframe: Timeframe,
    indicators: IndicatorConfig[],
    bars = 180,
    signal?: AbortSignal,
  ): Promise<ChartResponse> {
    if (IS_STATIC_MODE) return staticApi.getChart(symbol, timeframe, indicators, bars);
    const query = new URLSearchParams();
    query.set('timeframe', timeframe);
    query.set('bars', String(bars));
    if (indicators.length > 0) {
      query.set('indicators', JSON.stringify(indicators));
    }
    const chart = await request<ChartResponse>(
      `/chart/${encodeURIComponent(symbol)}?${query.toString()}`,
      { signal },
    );
    if (isCloudSessionActive()) {
      return {
        ...chart,
        current_feedback: lookupCloudFeedback(chart.symbol, chart.timeframe, chart.window_end),
      };
    }
    return chart;
  },

  async findSimilar(payload: SimilarRequest, signal?: AbortSignal): Promise<SimilarResponse> {
    if (IS_STATIC_MODE) return staticApi.findSimilar(payload);
    const res = await request<SimilarResponse>('/similar', {
      method: 'POST',
      body: JSON.stringify(payload),
      signal,
    });
    if (isCloudSessionActive()) {
      return {
        ...res,
        matches: res.matches.map((m) => ({
          ...m,
          current_feedback: lookupCloudFeedback(m.symbol, m.timeframe, m.window_end),
        })),
      };
    }
    return res;
  },

  async createFeedback(payload: FeedbackCreateRequest): Promise<FeedbackCreateResponse> {
    if (IS_STATIC_MODE) return staticApi.createFeedback(payload);
    if (isCloudSessionActive()) {
      const preview = await request<FeedbackSnapshot>('/snapshot-preview', {
        method: 'POST',
        body: JSON.stringify(payload),
      });
      const saved = await saveCloudSnapshot(preview);
      const taste_profile = await request<TasteProfile>('/taste-profile', {
        method: 'POST',
        body: JSON.stringify({ feedback_snapshots: getCachedCloudSnapshots() }),
      });
      return { snapshot: saved, taste_profile };
    }
    return request<FeedbackCreateResponse>('/feedback', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  },

  async listFeedback(signal?: AbortSignal): Promise<FeedbackListResponse> {
    if (IS_STATIC_MODE) return staticApi.listFeedback();
    if (isCloudSessionActive()) {
      const items = await listCloudSnapshotsFresh();
      const likes = items.filter((i) => i.action === 'like').length;
      return {
        items,
        total: items.length,
        likes,
        dislikes: items.length - likes,
      };
    }
    return request<FeedbackListResponse>('/feedback', { signal });
  },

  async deleteFeedback(id: string): Promise<FeedbackDeleteResponse> {
    if (IS_STATIC_MODE) return staticApi.deleteFeedback(id);
    if (isCloudSessionActive()) {
      const deleted = await deleteCloudSnapshot(id);
      const taste_profile = await request<TasteProfile>('/taste-profile', {
        method: 'POST',
        body: JSON.stringify({ feedback_snapshots: getCachedCloudSnapshots() }),
      });
      return { deleted, id, taste_profile };
    }
    return request<FeedbackDeleteResponse>(`/feedback/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    });
  },

  async getForYou(
    timeframe: Timeframe,
    mode: ForYouMode = 'all',
    limit = 24,
    offset = 0,
    signal?: AbortSignal,
  ): Promise<ForYouResponse> {
    if (IS_STATIC_MODE) return staticApi.getForYou(timeframe, mode, limit, offset);
    if (isCloudSessionActive()) {
      return request<ForYouResponse>('/for-you', {
        method: 'POST',
        body: JSON.stringify({
          timeframe,
          mode,
          limit,
          offset,
          feedback_snapshots: getCachedCloudSnapshots(),
        }),
        signal,
      });
    }
    const query = new URLSearchParams({
      timeframe,
      mode,
      limit: String(limit),
      offset: String(offset),
    });
    return request<ForYouResponse>(`/for-you?${query.toString()}`, { signal });
  },

  async getFeedItem(
    symbol: string,
    timeframe: Timeframe,
    template?: Partial<ForYouItem> | null,
    signal?: AbortSignal,
  ): Promise<ForYouItem | null> {
    if (IS_STATIC_MODE) {
      return staticApi.getFeedItem(symbol, timeframe, template);
    }
    try {
      const chart = await this.getChart(symbol, timeframe, [], 65, signal);
      if (chart.asset_type !== 'stock' || chart.symbol.toUpperCase() === 'GOLDBEES') {
        return null;
      }
      return {
        symbol: chart.symbol,
        name: chart.name,
        sector: chart.sector,
        asset_type: chart.asset_type,
        timeframe: chart.timeframe,
        window_end: chart.window_end,
        affinity_score: template?.affinity_score ?? 75,
        recommendation_type: template?.recommendation_type ?? 'cold_start',
        cluster_id: template?.cluster_id ?? null,
        cluster_label: template?.cluster_label ?? 'Selected setup',
        probe_hypothesis: template?.probe_hypothesis ?? null,
        explanation:
          template?.explanation ?? `Showing ${chart.symbol} on the ${chart.timeframe} timeframe.`,
        reasons: template?.reasons ?? [],
        factor_scores: template?.factor_scores ?? {},
        last_close: chart.stats.last_close,
        change_pct: chart.stats.change_pct,
        near_52w_high_pct: chart.stats.near_52w_high_pct,
        mini_candles: chart.candles.slice(-65),
        mini_indicators: [],
        current_feedback: chart.current_feedback,
      };
    } catch {
      return null;
    }
  },

  async listLayouts(signal?: AbortSignal): Promise<LayoutListResponse> {
    if (IS_STATIC_MODE) return staticApi.listLayouts();
    if (isCloudSessionActive()) {
      return { items: await listCloudLayoutsFresh() };
    }
    return request<LayoutListResponse>('/layouts', { signal });
  },

  async createLayout(payload: LayoutCreateRequest): Promise<ChartLayout> {
    if (IS_STATIC_MODE) return staticApi.createLayout(payload);
    if (isCloudSessionActive()) {
      return createCloudLayout(payload);
    }
    return request<ChartLayout>('/layouts', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  },

  async updateLayout(id: string, payload: LayoutUpdateRequest): Promise<ChartLayout> {
    if (IS_STATIC_MODE) return staticApi.updateLayout(id, payload);
    if (isCloudSessionActive()) {
      const updated = await updateCloudLayout(id, payload);
      if (!updated) {
        throw new ApiError(404, `Layout '${id}' not found.`);
      }
      return updated;
    }
    return request<ChartLayout>(`/layouts/${encodeURIComponent(id)}`, {
      method: 'PUT',
      body: JSON.stringify(payload),
    });
  },

  async deleteLayout(id: string): Promise<LayoutDeleteResponse> {
    if (IS_STATIC_MODE) return staticApi.deleteLayout(id);
    if (isCloudSessionActive()) {
      return { deleted: await deleteCloudLayout(id), id };
    }
    return request<LayoutDeleteResponse>(`/layouts/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    });
  },

  async listWatchlist(signal?: AbortSignal): Promise<WatchlistListResponse> {
    if (IS_STATIC_MODE) return staticApi.listWatchlist();
    if (isCloudSessionActive()) {
      return { items: await listCloudWatchlistFresh() };
    }
    return request<WatchlistListResponse>('/watchlist', { signal });
  },

  async addToWatchlist(payload: WatchlistAddRequest): Promise<WatchlistItem> {
    if (IS_STATIC_MODE) return staticApi.addToWatchlist(payload);
    const canonical = normalizeWatchlistSymbol(payload.symbol);
    if (!canonical) {
      throw new ApiError(400, 'Symbol cannot be empty');
    }
    const normalizedPayload: WatchlistAddRequest = { ...payload, symbol: canonical };
    if (isCloudSessionActive()) {
      return saveCloudWatchlistItem(normalizedPayload);
    }
    return request<WatchlistItem>('/watchlist', {
      method: 'POST',
      body: JSON.stringify(normalizedPayload),
    });
  },

  async removeFromWatchlist(symbol: string): Promise<WatchlistDeleteResponse> {
    if (IS_STATIC_MODE) return staticApi.removeFromWatchlist(symbol);
    const canonical = normalizeWatchlistSymbol(symbol);
    if (!canonical) {
      throw new ApiError(400, 'Symbol cannot be empty');
    }
    if (isCloudSessionActive()) {
      return { deleted: await deleteCloudWatchlistItem(canonical), symbol: canonical };
    }
    return request<WatchlistDeleteResponse>(`/watchlist/${encodeURIComponent(canonical)}`, {
      method: 'DELETE',
    });
  },

  getAllFundamentals(signal?: AbortSignal): Promise<FundamentalsBundleResponse> {
    if (IS_STATIC_MODE) return staticApi.getAllFundamentals();
    return request<FundamentalsBundleResponse>('/fundamentals', { signal });
  },

  getFundamentals(symbol: string, signal?: AbortSignal): Promise<FundamentalRecord> {
    if (IS_STATIC_MODE) return staticApi.getFundamentals(symbol);
    return request<FundamentalRecord>(`/fundamentals/${encodeURIComponent(symbol)}`, { signal });
  },

  getAllFinancials(signal?: AbortSignal): Promise<FinancialsBundleResponse> {
    if (IS_STATIC_MODE) return staticApi.getAllFinancials();
    return request<FinancialsBundleResponse>('/financials', { signal });
  },

  async getFinancials(
    symbol: string,
    signal?: AbortSignal,
  ): Promise<FinancialStatementsRecord | null> {
    if (IS_STATIC_MODE) return staticApi.getFinancials(symbol);
    try {
      return await request<FinancialStatementsRecord>(
        `/financials/${encodeURIComponent(symbol)}`,
        { signal },
      );
    } catch (err) {
      if (err instanceof ApiError && err.status === 404) {
        return null;
      }
      throw err;
    }
  },

  prefetchFundamentals(): void {
    if (IS_STATIC_MODE) {
      staticApi.prefetchFundamentals();
    }
  },

  prefetchFinancialsForSymbol(symbol: string): void {
    if (IS_STATIC_MODE && symbol.trim()) {
      staticApi.prefetchFinancialsForSymbol(symbol);
    }
  },

  refreshBhavcopy(): Promise<RefreshBhavcopyResponse> {
    if (IS_STATIC_MODE) return staticApi.refreshBhavcopy();
    return request<RefreshBhavcopyResponse>('/data/refresh-bhavcopy', {
      method: 'POST',
    });
  },
};
