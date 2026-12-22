import type {
  AssetType,
  CandleBar,
  ChartResponse,
  FinancialStatementBasis,
  FinancialStatementEmphasis,
  FinancialStatementFormat,
  FinancialStatementRow,
  FinancialStatementTable,
  FinancialStatementsRecord,
  FinancialStatementsSource,
  FinancialsBundleResponse,
  ForYouResponse,
  FundamentalRecord,
  FundamentalsBundleResponse,
  HealthResponse,
  SimilarResponse,
  Timeframe,
  UniverseItem,
} from '../types/api';

export const EPS = 1e-8;

export const FACTOR_KEYS = [
  'breakout_strength',
  'tight_base_before',
  'volume_surge',
  'near_52w_high',
  'trend_momentum',
  'ma_support_alignment',
  'rsi_extremity',
  'candle_bullish_thrust',
  'pullback_setup',
  'oversold_reversal',
  'upper_wick_rejection',
  'lower_wick_demand',
  'clean_candle_bodies',
  'trend_smoothness',
  'extension_from_ma',
  'gap_activity',
  'volatility_expansion',
  'weak_close_fade',
] as const;

export type FactorKey = (typeof FACTOR_KEYS)[number];

export const FACTOR_LABELS: Record<FactorKey, string> = {
  breakout_strength: 'Breakout Strength',
  tight_base_before: 'Tight Base / Coil',
  volume_surge: 'Volume Surge',
  near_52w_high: 'Near 52W High',
  trend_momentum: 'Trend Momentum',
  ma_support_alignment: 'MA Support & Alignment',
  rsi_extremity: 'RSI Momentum / Extremity',
  candle_bullish_thrust: 'Bullish Candle Thrust',
  pullback_setup: 'Uptrend Pullback',
  oversold_reversal: 'Oversold Reversal',
  upper_wick_rejection: 'Long Upper Wicks',
  lower_wick_demand: 'Long Lower Wicks',
  clean_candle_bodies: 'Clean Candle Bodies',
  trend_smoothness: 'Smooth Trend Action',
  extension_from_ma: 'Extended Above MA',
  gap_activity: 'Recent Price Gaps',
  volatility_expansion: 'Wide Range Bars',
  weak_close_fade: 'Intraday Fade / Weak Close',
};

export const TAG_KEYS = [
  'breakout',
  'breakdown',
  'tight_now',
  'tight_prior',
  'pullback',
  'near_52w_high',
  'bullish_thrust',
  'slope_20',
  'slope_50',
  'oversold_reversal',
  'rvol_peak',
  'rsi14',
] as const;

export interface StaticUniverseMeta extends UniverseItem {
  prev_close?: number;
  high_52w?: number;
  low_52w?: number;
}

export interface StaticBootstrapPayload {
  version: number;
  generated_at: string;
  bhavcopy_last_sync?: string | null;
  fundamentals_last_sync?: string | null;
  financials_last_sync?: string | null;
  health: HealthResponse;
  index_strip: UniverseItem[];
  default_chart: ChartResponse;
  default_similar: SimilarResponse;
}

export interface StaticFeedBootstrapPayload {
  version: number;
  generated_at: string;
  bhavcopy_last_sync?: string | null;
  fundamentals_last_sync?: string | null;
  financials_last_sync?: string | null;
  financials_shards?: boolean;
  health?: HealthResponse;
  index_strip?: UniverseItem[];
  feed: ForYouResponse;
}

export type FetchPriority = 'high' | 'low' | 'auto';

export interface StaticFetchOptions {
  priority?: FetchPriority;
}

export interface StaticMetaJson {
  version: number;
  generated_at: string;
  bhavcopy_last_sync?: string | null;
  fundamentals_last_sync?: string | null;
  financials_last_sync?: string | null;
  financials_shards?: boolean;
  health: HealthResponse & { static_mode?: boolean; financials_last_sync?: string | null };
  factor_keys?: string[];
  factor_labels?: Record<string, string>;
  index_strip_symbols?: string[];
  sectors: string[];
  universe: StaticUniverseMeta[];
}

export interface StaticSymbolJson {
  symbol: string;
  offset: number;
  count: number;
  time_runs: number[];
  window_end: string;
  last_close: number;
  prev_close: number;
  change_pct: number;
  high_52w: number;
  low_52w: number;
  near_52w_high_pct: number;
  has_volume: boolean;
  atr: number;
  atr_pct: number;
  traj: number[];
  morph: number[];
  regime: number[];
  factors: number[];
  tags: number[];
}

export interface StaticTimeframeJson {
  version: number;
  timeframe: Timeframe;
  binary_file: string;
  binary_v2_file?: string;
  ohlcv_encoding?: string;
  stride: number;
  fields: string[];
  total_bars: number;
  factor_keys: string[];
  tag_keys: string[];
  vector_dims: { traj: number; morph: number; regime: number };
  base_weights: [number, number, number];
  times: Array<string | number>;
  symbols: StaticSymbolJson[];
}

export interface LoadedSymbolData {
  symbol: string;
  name: string;
  sector: string;
  industry: string;
  assetType: AssetType;
  timeframe: Timeframe;
  windowEnd: string;
  lastClose: number;
  prevClose: number;
  changePct: number;
  high52w: number;
  low52w: number;
  near52wHighPct: number;
  hasVolume: boolean;
  atr: number;
  atrPct: number;
  count: number;
  offset: number;
  times: Array<string | number>;
  open: Float64Array;
  high: Float64Array;
  low: Float64Array;
  close: Float64Array;
  volume: Float64Array;
  atrSeries?: Float64Array;
  trajUnit: Float64Array;
  morphUnit: Float64Array;
  regimeUnit: Float64Array;
  regimeRaw: Float64Array;
  baseVector: Float64Array;
  baseUnit: Float64Array;
  factorVec: Float64Array;
  factorScores: Record<string, number>;
  candleTags: Record<string, number>;
}

export interface LoadedTimeframeBundle {
  timeframe: Timeframe;
  symbols: string[];
  symbolToIdx: Map<string, number>;
  entries: LoadedSymbolData[];
  indicatorCache: Map<string, unknown[]>;
  interMaCache: Map<string, unknown[]>;
}

const SYMBOL_ALIASES: Record<string, string> = {
  NIFTY50: 'NIFTY 50',
  NIFTY: 'NIFTY 50',
  '^NSEI': 'NIFTY 50',
  NIFTYBANK: 'NIFTY BANK',
  BANKNIFTY: 'NIFTY BANK',
  '^NSEBANK': 'NIFTY BANK',
  '^BSESN': 'SENSEX',
  'BSE SENSEX': 'SENSEX',
  NIFTYNEXT50: 'NIFTY NEXT 50',
  '^NSMIDCP': 'NIFTY NEXT 50',
  NIFTYMIDCAP50: 'NIFTY MIDCAP 50',
  '^NSEMDCP50': 'NIFTY MIDCAP 50',
  NIFTYSMLCAP50: 'NIFTY SMLCAP 50',
  'NIFTY SMALLCAP 50': 'NIFTY SMLCAP 50',
  NIFTYSMALLCAP50: 'NIFTY SMLCAP 50',
  NIFTYIT: 'NIFTY IT',
  '^CNXIT': 'NIFTY IT',
  NIFTYAUTO: 'NIFTY AUTO',
  '^CNXAUTO': 'NIFTY AUTO',
  NIFTYREALTY: 'NIFTY REALTY',
  '^CNXREALTY': 'NIFTY REALTY',
  NIFTYPHARMA: 'NIFTY PHARMA',
  '^CNXPHARMA': 'NIFTY PHARMA',
  NIFTYMETAL: 'NIFTY METAL',
  '^CNXMETAL': 'NIFTY METAL',
  'GOLDBEES.NS': 'GOLDBEES',
};

const STATIC_CACHE_NAME = 'nifty-static-v2';

const FIN_BASIS_TABLE: readonly FinancialStatementBasis[] = ['consolidated', 'standalone'];
const FIN_SOURCE_TABLE: readonly FinancialStatementsSource[] = ['screener', 'yfinance', 'none'];
const FIN_FORMAT_TABLE: readonly FinancialStatementFormat[] = ['cr', 'pct', 'eps', 'ratio'];
const FIN_EMPHASIS_TABLE: readonly FinancialStatementEmphasis[] = ['normal', 'subtotal', 'total'];

type StampDomain = 'bhavcopy' | 'fundamentals' | 'financials';

interface SyncStampCarrier {
  generated_at?: string | null;
  bhavcopy_last_sync?: string | null;
  fundamentals_last_sync?: string | null;
  financials_last_sync?: string | null;
  health?: {
    bhavcopy_last_sync?: string | null;
    fundamentals_last_sync?: string | null;
    financials_last_sync?: string | null;
  } | null;
}

interface CompactFinancialsItem {
  b?: number | string;
  u?: number | string;
  s?: number | string;
  t?: string | null;
  pl?: [number | string, number | string, number[], Array<[number, number, number | string, number | string, Array<number | null>]>];
  bs?: [number | string, number | string, number[], Array<[number, number, number | string, number | string, Array<number | null>]>];
  cf?: [number | string, number | string, number[], Array<[number, number, number | string, number | string, Array<number | null>]>];
}

interface CompactFinancialsShardPayload {
  v: number;
  shard: string;
  generated_at?: string | null;
  financials_last_sync?: string | null;
  k: string[];
  l: string[];
  y: string[];
  u?: string[];
  items: Record<string, CompactFinancialsItem>;
}

interface NetworkInformationLike {
  saveData?: boolean;
  effectiveType?: string;
  downlink?: number;
  rtt?: number;
}

export interface NiftyPreloads {
  bootstrap?: Promise<StaticBootstrapPayload | null>;
  feedBootstrap?: Promise<StaticFeedBootstrapPayload | null>;
  fundamentals?: Promise<FundamentalsBundleResponse | null>;
  logosManifest?: Promise<unknown>;
}

let bootstrapPromise: Promise<StaticBootstrapPayload | null> | null = null;
let bootstrapCache: StaticBootstrapPayload | null = null;
let feedBootstrapPromise: Promise<StaticFeedBootstrapPayload | null> | null = null;
let feedBootstrapCache: StaticFeedBootstrapPayload | null = null;
let metaPromise: Promise<StaticMetaJson> | null = null;
let metaBySymbolCache: Map<string, StaticUniverseMeta> | null = null;
let fundamentalsPromise: Promise<FundamentalsBundleResponse> | null = null;
let fundamentalsBundleCache: FundamentalsBundleResponse | null = null;
let fundamentalsBySymbolCache: Map<string, FundamentalRecord> | null = null;
let financialsPromise: Promise<FinancialsBundleResponse> | null = null;
let financialsBundleCache: FinancialsBundleResponse | null = null;
let financialsBySymbolCache: Map<string, FinancialStatementsRecord> | null = null;
let financialsShardsUnavailable = false;
let consumedPreloadedBootstrap = false;
let consumedPreloadedFeedBootstrap = false;
let consumedPreloadedFundamentals = false;
let feedBootstrapUsingPreload = false;
const financialsRecordCache = new Map<string, FinancialStatementsRecord>();
const loadedFinancialsShards = new Set<string>();
const financialsShardPromises = new Map<string, Promise<boolean>>();
const tfPromises = new Map<Timeframe, Promise<LoadedTimeframeBundle>>();
const activeStamps: Partial<Record<StampDomain, string>> = {};

type PriorityRequestInit = RequestInit & { priority?: FetchPriority };

interface BootstrapWindow extends Window {
  __NIFTY_BOOTSTRAP_PROMISE__?: Promise<StaticBootstrapPayload | null>;
  __NIFTY_PRELOADS__?: NiftyPreloads;
}

function getPreloads(): NiftyPreloads | undefined {
  if (typeof window === 'undefined') return undefined;
  return (window as BootstrapWindow).__NIFTY_PRELOADS__;
}

function staticDataBaseUrl(): string {
  const base = import.meta.env.BASE_URL || '/';
  const normalized = base.endsWith('/') ? base : `${base}/`;
  return `${normalized}static-data`;
}

function fetchWithPriority(url: string, priority?: FetchPriority): Promise<Response> {
  if (!priority) {
    return fetch(url);
  }
  const init: PriorityRequestInit = { priority };
  return fetch(url, init);
}

function updateSyncStamps(src: SyncStampCarrier | null | undefined): void {
  if (!src || typeof src !== 'object') return;
  const gen = typeof src.generated_at === 'string' && src.generated_at ? src.generated_at : undefined;
  const bhavRaw = src.bhavcopy_last_sync || src.health?.bhavcopy_last_sync || undefined;
  const finRaw = src.financials_last_sync || src.health?.financials_last_sync || undefined;
  const bhav = bhavRaw || gen;
  if (bhav) activeStamps.bhavcopy = bhav;
  const fin = finRaw || gen;
  if (fin) activeStamps.financials = fin;
  // Fundamentals are daily price-scaled against Bhavcopy and refreshed alongside financials weekly.
  const bhavPart = bhavRaw ?? activeStamps.bhavcopy;
  const finPart = finRaw ?? activeStamps.financials;
  const fund =
    bhavPart && finPart && bhavPart !== finPart
      ? `${bhavPart}|${finPart}`
      : (bhavPart || finPart || gen);
  if (fund) activeStamps.fundamentals = fund;
}

function buildStampedCacheKey(url: string, stamp: string): string {
  const sep = url.includes('?') ? '&' : '?';
  return `${url}${sep}v=${encodeURIComponent(stamp)}`;
}

function resolvePathname(url: string): string {
  try {
    const base = typeof window !== 'undefined' ? window.location.origin : 'https://localhost';
    return new URL(url, base).pathname;
  } catch {
    return url.split('?')[0];
  }
}

async function hasStaticCacheEntries(): Promise<boolean> {
  if (typeof caches === 'undefined') return false;
  try {
    if (!(await caches.has(STATIC_CACHE_NAME))) return false;
    const cache = await caches.open(STATIC_CACHE_NAME);
    const keys = await cache.keys();
    return keys.length > 0;
  } catch {
    return false;
  }
}

async function ensureActiveStampForCache(
  domain: StampDomain,
  callerRank: 1 | 2 | 3 = 3,
): Promise<void> {
  if (activeStamps[domain]) return;
  if (!(await hasStaticCacheEntries())) return;
  // Strictly acyclic rank order prevents mutual awaits:
  // Rank 0: loadBootstrap(), <head>-preloaded loadFeedBootstrap()
  // Rank 1: loadMeta() -> waits only on Rank 0
  // Rank 2: non-preloaded loadFeedBootstrap() -> waits only on Rank 0 or Rank 1
  // Rank 3: loadTimeframeBundle(), loadFundamentals(), loadFinancialsShard() -> waits on Rank 0..2
  if (bootstrapPromise || hasPreloadedBootstrap()) {
    await loadBootstrap().catch(() => null);
    if (activeStamps[domain]) return;
  }
  if (feedBootstrapUsingPreload || hasPreloadedFeedBootstrap()) {
    await loadFeedBootstrap().catch(() => null);
    if (activeStamps[domain]) return;
  }
  if (callerRank >= 2 && metaPromise) {
    await metaPromise.catch(() => null);
    if (activeStamps[domain]) return;
  }
  if (callerRank >= 3 && feedBootstrapPromise) {
    await feedBootstrapPromise.catch(() => null);
  }
}

function scheduleIdleTask(fn: () => void): void {
  if (typeof window !== 'undefined') {
    const win = window as Window & {
      requestIdleCallback?: (cb: () => void, opts?: { timeout?: number }) => number;
    };
    if (typeof win.requestIdleCallback === 'function') {
      win.requestIdleCallback(fn, { timeout: 2000 });
      return;
    }
  }
  setTimeout(fn, 0);
}

async function matchStaticCache(url: string, domain: StampDomain): Promise<Response | null> {
  const stamp = activeStamps[domain];
  if (!stamp || typeof caches === 'undefined') return null;
  try {
    const cache = await caches.open(STATIC_CACHE_NAME);
    const key = buildStampedCacheKey(url, stamp);
    const hit = await cache.match(key);
    return hit ?? null;
  } catch {
    return null;
  }
}

function storeStaticCache(
  url: string,
  domain: StampDomain,
  response: Response,
  stampOverride?: string,
): void {
  const stamp = stampOverride ?? activeStamps[domain];
  if (!stamp || !response.ok || typeof caches === 'undefined') return;
  const key = buildStampedCacheKey(url, stamp);
  const targetPath = resolvePathname(url);
  void (async () => {
    try {
      const cache = await caches.open(STATIC_CACHE_NAME);
      await cache.put(key, response);
      const keys = await cache.keys();
      const fullKeyUrl =
        typeof window !== 'undefined' ? new URL(key, window.location.origin).href : key;
      const staleDeletes: Array<Promise<boolean>> = [];
      for (const req of keys) {
        if (req.url !== fullKeyUrl && resolvePathname(req.url) === targetPath) {
          staleDeletes.push(cache.delete(req));
        }
      }
      if (staleDeletes.length > 0) {
        await Promise.all(staleDeletes);
      }
    } catch {
      // Fail open when Cache API is blocked or quota is exceeded
    }
  })();
}

interface PendingCacheWrite {
  url: string;
  domain: StampDomain;
  responseClone: Response;
}

async function fetchCachedOrNetwork(
  url: string,
  domain: StampDomain,
  priority?: FetchPriority,
): Promise<{ response: Response; fromCache: boolean; pendingWrite?: PendingCacheWrite }> {
  const cached = await matchStaticCache(url, domain);
  if (cached) {
    return { response: cached, fromCache: true };
  }
  const response = await fetchWithPriority(url, priority);
  if (response.ok && typeof caches !== 'undefined') {
    let clone: Response | undefined;
    try {
      clone = response.clone();
    } catch {
      clone = undefined;
    }
    if (clone) {
      if (activeStamps[domain]) {
        storeStaticCache(url, domain, clone);
      } else {
        return {
          response,
          fromCache: false,
          pendingWrite: { url, domain, responseClone: clone },
        };
      }
    }
  }
  return { response, fromCache: false };
}

export function isConstrainedConnection(): boolean {
  if (typeof navigator === 'undefined') return false;
  const conn = (navigator as Navigator & { connection?: NetworkInformationLike }).connection;
  if (!conn) return false;
  if (conn.saveData === true) return true;
  const eff = (conn.effectiveType ?? '').toLowerCase();
  if (eff === 'slow-2g' || eff === '2g' || eff === '3g') return true;
  if (typeof conn.downlink === 'number' && conn.downlink > 0 && conn.downlink < 3) return true;
  if (typeof conn.rtt === 'number' && conn.rtt >= 120) return true;
  return false;
}

export function hasPreloadedBootstrap(): boolean {
  if (consumedPreloadedBootstrap) return false;
  if (typeof window === 'undefined') return false;
  const win = window as BootstrapWindow;
  return Boolean(win.__NIFTY_PRELOADS__?.bootstrap ?? win.__NIFTY_BOOTSTRAP_PROMISE__);
}

export function hasPreloadedFeedBootstrap(): boolean {
  if (consumedPreloadedFeedBootstrap) return false;
  return Boolean(getPreloads()?.feedBootstrap);
}

export function getCachedBootstrap(): StaticBootstrapPayload | null {
  return bootstrapCache;
}

export function getCachedFeedBootstrap(): StaticFeedBootstrapPayload | null {
  return feedBootstrapCache;
}

export async function clearStaticCaches(): Promise<void> {
  bootstrapPromise = null;
  bootstrapCache = null;
  feedBootstrapPromise = null;
  feedBootstrapCache = null;
  metaPromise = null;
  metaBySymbolCache = null;
  fundamentalsPromise = null;
  fundamentalsBundleCache = null;
  fundamentalsBySymbolCache = null;
  financialsPromise = null;
  financialsBundleCache = null;
  financialsBySymbolCache = null;
  financialsShardsUnavailable = false;
  consumedPreloadedBootstrap = true;
  consumedPreloadedFeedBootstrap = true;
  consumedPreloadedFundamentals = true;
  feedBootstrapUsingPreload = false;
  financialsRecordCache.clear();
  loadedFinancialsShards.clear();
  financialsShardPromises.clear();
  tfPromises.clear();
  delete activeStamps.bhavcopy;
  delete activeStamps.fundamentals;
  delete activeStamps.financials;

  if (typeof caches !== 'undefined') {
    try {
      await caches.delete(STATIC_CACHE_NAME);
    } catch {
      // Ignore Cache API errors
    }
  }
}

export function loadBootstrap(): Promise<StaticBootstrapPayload | null> {
  if (!bootstrapPromise) {
    let preloaded: Promise<StaticBootstrapPayload | null> | undefined;
    if (!consumedPreloadedBootstrap && typeof window !== 'undefined') {
      const win = window as BootstrapWindow;
      preloaded = win.__NIFTY_PRELOADS__?.bootstrap ?? win.__NIFTY_BOOTSTRAP_PROMISE__;
      if (preloaded) {
        consumedPreloadedBootstrap = true;
      }
    }

    const rawPromise: Promise<StaticBootstrapPayload | null> = preloaded
      ? Promise.resolve(preloaded).catch(() => null)
      : fetchWithPriority(`${staticDataBaseUrl()}/bootstrap.json`, 'high')
          .then(async (res) => {
            if (!res.ok) return null;
            return (await res.json()) as StaticBootstrapPayload;
          })
          .catch(() => null);

    bootstrapPromise = rawPromise
      .then((payload) => {
        if (
          !payload ||
          typeof payload !== 'object' ||
          !payload.health ||
          !Array.isArray(payload.index_strip) ||
          !payload.default_chart ||
          !payload.default_similar
        ) {
          return null;
        }
        bootstrapCache = payload;
        updateSyncStamps(payload);
        return payload;
      })
      .catch(() => null);
  }
  return bootstrapPromise;
}

function persistPreloadedFeedBootstrap(url: string, data: StaticFeedBootstrapPayload): void {
  if (typeof caches === 'undefined') return;
  scheduleIdleTask(() => {
    try {
      const stamp = activeStamps.bhavcopy || data.bhavcopy_last_sync || data.generated_at;
      if (!stamp) return;
      const resp = new Response(JSON.stringify(data), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      });
      storeStaticCache(url, 'bhavcopy', resp, stamp);
    } catch {
      // Fail open
    }
  });
}

export function loadFeedBootstrap(
  options?: StaticFetchOptions,
): Promise<StaticFeedBootstrapPayload | null> {
  if (!feedBootstrapPromise) {
    const url = `${staticDataBaseUrl()}/feed_bootstrap.json`;
    let preloaded: Promise<StaticFeedBootstrapPayload | null> | undefined;
    if (!consumedPreloadedFeedBootstrap) {
      preloaded = getPreloads()?.feedBootstrap;
      if (preloaded) {
        consumedPreloadedFeedBootstrap = true;
        feedBootstrapUsingPreload = true;
      }
    }

    const fetchFromCacheOrNet = async (
      skipStampWait: boolean,
    ): Promise<StaticFeedBootstrapPayload | null> => {
      try {
        if (!skipStampWait) {
          await ensureActiveStampForCache('bhavcopy', 2);
        }
        const { response, pendingWrite } = await fetchCachedOrNetwork(
          url,
          'bhavcopy',
          options?.priority ?? 'high',
        );
        if (!response.ok) return null;
        const payload = (await response.json()) as StaticFeedBootstrapPayload;
        if (
          !payload ||
          typeof payload !== 'object' ||
          !payload.feed ||
          !Array.isArray(payload.feed.items)
        ) {
          return null;
        }
        feedBootstrapCache = payload;
        updateSyncStamps(payload);
        if (pendingWrite) {
          storeStaticCache(
            pendingWrite.url,
            pendingWrite.domain,
            pendingWrite.responseClone,
            activeStamps.bhavcopy,
          );
        }
        return payload;
      } catch {
        return null;
      }
    };

    const promise = (async (): Promise<StaticFeedBootstrapPayload | null> => {
      if (preloaded) {
        try {
          const payload = await preloaded;
          if (
            payload &&
            typeof payload === 'object' &&
            payload.feed &&
            Array.isArray(payload.feed.items)
          ) {
            feedBootstrapCache = payload;
            updateSyncStamps(payload);
            persistPreloadedFeedBootstrap(url, payload);
            return payload;
          }
        } catch {
          // Fall back to network fetch below without waiting on meta (staying Rank 0)
        }
        return fetchFromCacheOrNet(true);
      }
      return fetchFromCacheOrNet(false);
    })();

    feedBootstrapPromise = promise;
    void promise.then((res) => {
      if (res === null && feedBootstrapPromise === promise) {
        feedBootstrapPromise = null;
        feedBootstrapUsingPreload = false;
      }
    });
  }
  return feedBootstrapPromise;
}

export function prefetchFeedBootstrap(): Promise<StaticFeedBootstrapPayload | null> {
  return loadFeedBootstrap({ priority: 'low' }).catch(() => null);
}

export function l2Normalize(values: ArrayLike<number>): Float64Array {
  const n = values.length;
  const out = new Float64Array(n);
  let sumSq = 0;
  for (let i = 0; i < n; i += 1) {
    const v = values[i];
    sumSq += v * v;
  }
  const norm = Math.sqrt(sumSq);
  if (norm > EPS) {
    for (let i = 0; i < n; i += 1) {
      out[i] = values[i] / norm;
    }
  }
  return out;
}

function sigmoidScalar(x: number): number {
  const c = x < -30 ? -30 : x > 30 ? 30 : x;
  return 1.0 / (1.0 + Math.exp(-c));
}

function clamp01(x: number): number {
  return x < 0 ? 0 : x > 1 ? 1 : x;
}

/** Fallback computation of the 8 subtle candle/price-action factors when loading a legacy 10-factor bundle. */
function computeMissingSubtleFactors(
  open: Float64Array,
  high: Float64Array,
  low: Float64Array,
  close: Float64Array,
  atrVal: number,
  factorScores: Record<string, number>,
): void {
  const n = close.length;
  if (n < 2) return;
  const atr = Math.max(atrVal, EPS);
  const k3 = Math.min(n, 3);
  const k5 = Math.min(n, 5);

  const uBars: number[] = [];
  const lBars: number[] = [];
  const fadeBars: number[] = [];
  const rngAtr3: number[] = [];
  let sumAbsBody3 = 0;
  let sumWick3 = 0;
  for (let i = n - k3; i < n; i += 1) {
    const o = open[i];
    const h = high[i];
    const l = low[i];
    const c = close[i];
    const rng = Math.max(h - l, EPS);
    const upper = Math.max(0, h - Math.max(o, c));
    const lower = Math.max(0, Math.min(o, c) - l);
    const uFrac = upper / rng;
    const lFrac = lower / rng;
    const uAtr = upper / atr;
    const lAtr = lower / atr;
    const rngAtr = (h - l) / atr;
    const closeLoc = clamp01((c - l) / rng);

    uBars.push(sigmoidScalar((uFrac - 0.34) / 0.11) * sigmoidScalar((uAtr - 0.38) / 0.18));
    lBars.push(sigmoidScalar((lFrac - 0.34) / 0.11) * sigmoidScalar((lAtr - 0.38) / 0.18));
    fadeBars.push(
      sigmoidScalar((1.0 - closeLoc - 0.58) / 0.13) * sigmoidScalar((rngAtr - 0.65) / 0.28),
    );
    rngAtr3.push(rngAtr);
    sumAbsBody3 += Math.abs(c - o) / rng;
    sumWick3 += uFrac + lFrac;
  }

  let sumAbsBody5 = 0;
  let sumWick5 = 0;
  for (let i = n - k5; i < n; i += 1) {
    const o = open[i];
    const h = high[i];
    const l = low[i];
    const c = close[i];
    const rng = Math.max(h - l, EPS);
    sumAbsBody5 += Math.abs(c - o) / rng;
    sumWick5 += (Math.max(0, h - Math.max(o, c)) + Math.max(0, Math.min(o, c) - l)) / rng;
  }

  if (factorScores.upper_wick_rejection === undefined) {
    const maxU = Math.max(...uBars);
    factorScores.upper_wick_rejection = clamp01(0.55 * maxU + 0.45 * uBars[uBars.length - 1]);
  }
  if (factorScores.lower_wick_demand === undefined) {
    const maxL = Math.max(...lBars);
    factorScores.lower_wick_demand = clamp01(0.55 * maxL + 0.45 * lBars[lBars.length - 1]);
  }
  if (factorScores.clean_candle_bodies === undefined) {
    const body = 0.65 * (sumAbsBody3 / k3) + 0.35 * (sumAbsBody5 / k5);
    const lowWick = 1.0 - (0.65 * (sumWick3 / k3) + 0.35 * (sumWick5 / k5));
    const rawClean =
      0.5 * sigmoidScalar((body - 0.52) / 0.14) + 0.5 * sigmoidScalar((lowWick - 0.52) / 0.14);
    const meanRng3 = rngAtr3.reduce((a, b) => a + b, 0) / rngAtr3.length;
    factorScores.clean_candle_bodies = clamp01(
      rawClean * (0.25 + 0.75 * sigmoidScalar((meanRng3 - 0.3) / 0.18)),
    );
  }
  if (factorScores.trend_smoothness === undefined) {
    const sLen = Math.min(n, 20);
    const start = n - sLen;
    let sumX = 0;
    let sumY = 0;
    for (let i = 0; i < sLen; i += 1) {
      sumX += i;
      sumY += close[start + i];
    }
    const meanX = sumX / sLen;
    const meanY = sumY / sLen;
    let cov = 0;
    let varX = 0;
    let varY = 0;
    for (let i = 0; i < sLen; i += 1) {
      const dx = i - meanX;
      const dy = close[start + i] - meanY;
      cov += dx * dy;
      varX += dx * dx;
      varY += dy * dy;
    }
    const r2 = varX > EPS && varY > EPS ? clamp01((cov * cov) / (varX * varY)) : 0;
    let pathLen = 0;
    let overlapSum = 0;
    for (let i = start + 1; i < n; i += 1) {
      pathLen += Math.abs(close[i] - close[i - 1]);
      const ovLo = Math.max(low[i], low[i - 1]);
      const ovHi = Math.min(high[i], high[i - 1]);
      const unionRng = Math.max(high[i], high[i - 1]) - Math.min(low[i], low[i - 1]);
      overlapSum += unionRng > EPS ? Math.max(0, ovHi - ovLo) / unionRng : 1;
    }
    const effRatio = clamp01(Math.abs(close[n - 1] - close[start]) / Math.max(pathLen, EPS));
    const nonOverlap = clamp01(1.0 - overlapSum / Math.max(sLen - 1, 1));
    factorScores.trend_smoothness = clamp01(0.45 * r2 + 0.35 * effRatio + 0.2 * nonOverlap);
  }
  if (factorScores.extension_from_ma === undefined) {
    const maLen = Math.min(n, 20);
    let maSum = 0;
    for (let i = n - maLen; i < n; i += 1) maSum += close[i];
    const ma20 = maSum / maLen;
    factorScores.extension_from_ma = clamp01(sigmoidScalar(((close[n - 1] - ma20) / atr - 1.9) / 0.65));
  }
  if (factorScores.gap_activity === undefined) {
    const g = Math.min(n - 1, 5);
    const gaps: number[] = [];
    for (let i = n - g; i < n; i += 1) {
      gaps.push(Math.abs(open[i] - close[i - 1]) / atr);
    }
    const recent3 = gaps.slice(-Math.min(gaps.length, 3));
    const metric = 0.65 * Math.max(...recent3, 0) + 0.35 * Math.max(...gaps, 0);
    factorScores.gap_activity = clamp01(sigmoidScalar((metric - 0.65) / 0.28));
  }
  if (factorScores.volatility_expansion === undefined) {
    const metric = 0.6 * Math.max(...rngAtr3) + 0.4 * rngAtr3[rngAtr3.length - 1];
    factorScores.volatility_expansion = clamp01(sigmoidScalar((metric - 1.45) / 0.38));
  }
  if (factorScores.weak_close_fade === undefined) {
    const maxF = Math.max(...fadeBars);
    factorScores.weak_close_fade = clamp01(0.55 * maxF + 0.45 * fadeBars[fadeBars.length - 1]);
  }
}

function expandTimeRuns(
  timesTable: Array<string | number>,
  timeRuns: number[],
  expectedCount: number,
): Array<string | number> {
  const out: Array<string | number> = [];
  for (let i = 0; i + 1 < timeRuns.length; i += 2) {
    const start = timeRuns[i];
    const len = timeRuns[i + 1];
    for (let k = 0; k < len; k += 1) {
      out.push(timesTable[start + k]);
    }
  }
  if (out.length > expectedCount) {
    return out.slice(out.length - expectedCount);
  }
  return out;
}

export function resolveSymbolName(raw: string): string {
  const trimmed = raw.trim().toUpperCase();
  if (SYMBOL_ALIASES[trimmed]) return SYMBOL_ALIASES[trimmed];
  if (trimmed.endsWith('.NS') || trimmed.endsWith('.BO')) {
    const stripped = trimmed.slice(0, -3);
    return SYMBOL_ALIASES[stripped] ?? stripped;
  }
  return trimmed;
}

export function financialsShardId(symbol: string): string {
  const canonical = resolveSymbolName(symbol).trim().toUpperCase();
  let h = 0x811c9dc5;
  for (let i = 0; i < canonical.length; i += 1) {
    const code = canonical.charCodeAt(i);
    if (code < 0x80) {
      h ^= code;
      h = Math.imul(h, 0x01000193) >>> 0;
    } else {
      const bytes = new TextEncoder().encode(canonical[i]);
      for (let b = 0; b < bytes.length; b += 1) {
        h ^= bytes[b];
        h = Math.imul(h, 0x01000193) >>> 0;
      }
    }
  }
  return (h & 0x0f).toString(16);
}

function decodeEnum<T extends string>(code: number | string | undefined, table: readonly T[]): T {
  if (typeof code === 'number' && code >= 0 && code < table.length) {
    return table[code];
  }
  if (typeof code === 'string' && code.length > 0) {
    return code as T;
  }
  return table[0];
}

function decodeCompactFinancialsShard(
  payload: CompactFinancialsShardPayload,
): Map<string, FinancialStatementsRecord> {
  const keysTbl = Array.isArray(payload.k) ? payload.k : [];
  const labelsTbl = Array.isArray(payload.l) ? payload.l : [];
  const yearsTbl = Array.isArray(payload.y) ? payload.y : [];
  const unitsTbl = Array.isArray(payload.u) && payload.u.length > 0 ? payload.u : ['₹ Cr'];

  const decodeTable = (
    rawTbl: CompactFinancialsItem['pl'],
  ): FinancialStatementTable | null => {
    if (!Array.isArray(rawTbl) || rawTbl.length < 4) return null;
    const basis = decodeEnum(rawTbl[0], FIN_BASIS_TABLE);
    const uRaw = rawTbl[1];
    const unit =
      typeof uRaw === 'number' && uRaw >= 0 && uRaw < unitsTbl.length
        ? unitsTbl[uRaw]
        : typeof uRaw === 'string' && uRaw
          ? uRaw
          : '₹ Cr';
    const years = rawTbl[2].map((idx) => yearsTbl[idx] ?? '');
    const rows: FinancialStatementRow[] = rawTbl[3].map((r) => ({
      key: keysTbl[r[0]] ?? '',
      label: labelsTbl[r[1]] ?? '',
      format: decodeEnum(r[2], FIN_FORMAT_TABLE),
      emphasis: decodeEnum(r[3], FIN_EMPHASIS_TABLE),
      values: r[4],
    }));
    return { basis, unit, years, rows };
  };

  const result = new Map<string, FinancialStatementsRecord>();
  const items = payload.items ?? {};
  for (const [sym, rec] of Object.entries(items)) {
    if (!rec || typeof rec !== 'object') continue;
    const uRaw = rec.u ?? 0;
    const unit =
      typeof uRaw === 'number' && uRaw >= 0 && uRaw < unitsTbl.length
        ? unitsTbl[uRaw]
        : typeof uRaw === 'string' && uRaw
          ? uRaw
          : '₹ Cr';
    const decoded: FinancialStatementsRecord = {
      symbol: sym,
      basis: decodeEnum(rec.b, FIN_BASIS_TABLE),
      unit,
      profit_loss: decodeTable(rec.pl),
      balance_sheet: decodeTable(rec.bs),
      cash_flow: decodeTable(rec.cf),
      source: decodeEnum(rec.s, FIN_SOURCE_TABLE),
      updated_at: rec.t ?? null,
    };
    result.set(sym, decoded);
    const canonical = resolveSymbolName(sym);
    if (!result.has(canonical)) {
      result.set(canonical, decoded);
    }
  }
  return result;
}

export async function loadMeta(options?: StaticFetchOptions): Promise<StaticMetaJson> {
  if (!metaPromise) {
    const url = `${staticDataBaseUrl()}/meta.json`;
    const promise = (async () => {
      await ensureActiveStampForCache('bhavcopy', 1);
      const { response, pendingWrite } = await fetchCachedOrNetwork(
        url,
        'bhavcopy',
        options?.priority ?? 'auto',
      );
      if (!response.ok) {
        throw new Error(`Failed to load static market metadata (${response.status})`);
      }
      const data = (await response.json()) as StaticMetaJson;
      updateSyncStamps(data);
      if (pendingWrite) {
        storeStaticCache(
          pendingWrite.url,
          pendingWrite.domain,
          pendingWrite.responseClone,
          activeStamps.bhavcopy,
        );
      }
      const map = new Map<string, StaticUniverseMeta>();
      for (const item of data.universe) {
        map.set(item.symbol, item);
      }
      metaBySymbolCache = map;
      return data;
    })();
    metaPromise = promise;
    promise.catch(() => {
      if (metaPromise === promise) {
        metaPromise = null;
      }
    });
  }
  return metaPromise;
}

export function prefetchMeta(): Promise<StaticMetaJson | null> {
  return loadMeta({ priority: 'low' }).catch(() => null);
}

export async function getMetaBySymbol(): Promise<Map<string, StaticUniverseMeta>> {
  if (!metaBySymbolCache) {
    await loadMeta();
  }
  return metaBySymbolCache ?? new Map();
}

function hydrateFundamentalsBundle(data: FundamentalsBundleResponse): FundamentalsBundleResponse {
  if (!data || typeof data !== 'object' || !data.items || typeof data.items !== 'object') {
    throw new Error('Invalid static fundamentals payload');
  }
  const bhavPart = activeStamps.bhavcopy;
  const finPart = activeStamps.financials;
  if (!activeStamps.fundamentals) {
    activeStamps.fundamentals =
      bhavPart && finPart && bhavPart !== finPart
        ? `${bhavPart}|${finPart}`
        : (bhavPart || data.fundamentals_last_sync || data.generated_at);
  }
  const map = new Map<string, FundamentalRecord>();
  for (const [key, record] of Object.entries(data.items)) {
    if (!record) continue;
    map.set(key, record);
    const canonical = resolveSymbolName(record.symbol || key);
    if (!map.has(canonical)) {
      map.set(canonical, record);
    }
  }
  fundamentalsBundleCache = data;
  fundamentalsBySymbolCache = map;
  return data;
}

function persistPreloadedFundamentals(url: string, data: FundamentalsBundleResponse): void {
  if (typeof caches === 'undefined') return;
  scheduleIdleTask(() => {
    void (async () => {
      try {
        if (!activeStamps.bhavcopy) {
          if (bootstrapPromise) await bootstrapPromise.catch(() => null);
          else if (feedBootstrapPromise) await feedBootstrapPromise.catch(() => null);
          else if (metaPromise) await metaPromise.catch(() => null);
        }
        const stamp =
          activeStamps.fundamentals || data.fundamentals_last_sync || data.generated_at;
        if (!stamp) return;
        const resp = new Response(JSON.stringify(data), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        });
        storeStaticCache(url, 'fundamentals', resp, stamp);
      } catch {
        // Fail open
      }
    })();
  });
}

export async function loadFundamentals(
  options?: StaticFetchOptions,
): Promise<FundamentalsBundleResponse> {
  if (!fundamentalsPromise) {
    const url = `${staticDataBaseUrl()}/fundamentals.json`;
    let preloaded: Promise<FundamentalsBundleResponse | null> | undefined;
    if (!consumedPreloadedFundamentals) {
      preloaded = getPreloads()?.fundamentals;
      if (preloaded) {
        consumedPreloadedFundamentals = true;
      }
    }

    const fetchFromCacheOrNet = async (): Promise<FundamentalsBundleResponse> => {
      await ensureActiveStampForCache('fundamentals');
      const { response, pendingWrite } = await fetchCachedOrNetwork(
        url,
        'fundamentals',
        options?.priority ?? 'auto',
      );
      if (!response.ok) {
        throw new Error(`Failed to load static fundamentals (${response.status})`);
      }
      const data = (await response.json()) as FundamentalsBundleResponse;
      const hydrated = hydrateFundamentalsBundle(data);
      if (pendingWrite) {
        void (async () => {
          if (!activeStamps.bhavcopy) {
            if (bootstrapPromise) await bootstrapPromise.catch(() => null);
            else if (feedBootstrapPromise) await feedBootstrapPromise.catch(() => null);
            else if (metaPromise) await metaPromise.catch(() => null);
          }
          storeStaticCache(
            pendingWrite.url,
            pendingWrite.domain,
            pendingWrite.responseClone,
            activeStamps.fundamentals,
          );
        })();
      }
      return hydrated;
    };

    const promise = (async () => {
      if (preloaded) {
        try {
          const val = await preloaded;
          if (val && typeof val === 'object' && val.items && typeof val.items === 'object') {
            const hydrated = hydrateFundamentalsBundle(val);
            persistPreloadedFundamentals(url, hydrated);
            return hydrated;
          }
        } catch {
          // Fall back to cached/network fetch
        }
      }
      return fetchFromCacheOrNet();
    })();

    fundamentalsPromise = promise;
    promise.catch(() => {
      if (fundamentalsPromise === promise) {
        fundamentalsPromise = null;
      }
    });
  }
  return fundamentalsPromise;
}

export function prefetchFundamentals(): Promise<FundamentalsBundleResponse | null> {
  return loadFundamentals({ priority: 'low' }).catch(() => null);
}

export async function getFundamentalsBundle(): Promise<FundamentalsBundleResponse> {
  if (fundamentalsBundleCache) {
    return fundamentalsBundleCache;
  }
  return loadFundamentals();
}

export async function getFundamentalsBySymbol(): Promise<Map<string, FundamentalRecord>> {
  if (!fundamentalsBySymbolCache) {
    await loadFundamentals();
  }
  return fundamentalsBySymbolCache ?? new Map();
}

export async function loadFinancials(
  options?: StaticFetchOptions,
): Promise<FinancialsBundleResponse> {
  if (!financialsPromise) {
    const url = `${staticDataBaseUrl()}/financials.json`;
    const promise = (async () => {
      const { response, pendingWrite } = await fetchCachedOrNetwork(
        url,
        'financials',
        options?.priority ?? 'auto',
      );
      if (!response.ok) {
        throw new Error(`Failed to load static financial statements (${response.status})`);
      }
      const data = (await response.json()) as FinancialsBundleResponse;
      if (!data || typeof data !== 'object' || !data.items || typeof data.items !== 'object') {
        throw new Error('Invalid static financial statements payload');
      }
      updateSyncStamps({
        financials_last_sync: data.financials_last_sync,
        generated_at: data.generated_at,
      });
      if (pendingWrite) {
        storeStaticCache(
          pendingWrite.url,
          pendingWrite.domain,
          pendingWrite.responseClone,
          data.financials_last_sync || data.generated_at,
        );
      }
      const map = new Map<string, FinancialStatementsRecord>();
      for (const [key, record] of Object.entries(data.items)) {
        if (!record) continue;
        map.set(key, record);
        financialsRecordCache.set(key, record);
        const canonical = resolveSymbolName(record.symbol || key);
        if (!map.has(canonical)) {
          map.set(canonical, record);
        }
        if (!financialsRecordCache.has(canonical)) {
          financialsRecordCache.set(canonical, record);
        }
      }
      financialsBundleCache = data;
      financialsBySymbolCache = map;
      return data;
    })();
    financialsPromise = promise;
    promise.catch(() => {
      if (financialsPromise === promise) {
        financialsPromise = null;
      }
    });
  }
  return financialsPromise;
}

export function prefetchFinancials(): Promise<FinancialsBundleResponse | null> {
  return loadFinancials({ priority: 'low' }).catch(() => null);
}

export async function getFinancialsBundle(): Promise<FinancialsBundleResponse> {
  if (financialsBundleCache) {
    return financialsBundleCache;
  }
  return loadFinancials();
}

export async function getFinancialsBySymbol(): Promise<Map<string, FinancialStatementsRecord>> {
  if (!financialsBySymbolCache) {
    await loadFinancials();
  }
  return financialsBySymbolCache ?? new Map();
}

async function loadFinancialsShard(
  shardId: string,
  options?: StaticFetchOptions,
): Promise<boolean> {
  if (loadedFinancialsShards.has(shardId)) return true;
  if (financialsShardsUnavailable) return false;

  const existing = financialsShardPromises.get(shardId);
  if (existing) return existing;

  const url = `${staticDataBaseUrl()}/financials/b_${shardId}.json`;
  const promise = (async (): Promise<boolean> => {
    await ensureActiveStampForCache('financials');
    const { response, pendingWrite } = await fetchCachedOrNetwork(
      url,
      'financials',
      options?.priority ?? 'auto',
    );
    if (response.status === 404) {
      financialsShardsUnavailable = true;
      return false;
    }
    if (!response.ok) {
      throw new Error(`Failed to load financial shard ${shardId} (${response.status})`);
    }
    const contentType = (response.headers.get('content-type') ?? '').toLowerCase();
    if (contentType.includes('text/html')) {
      financialsShardsUnavailable = true;
      return false;
    }
    const payload = (await response.json()) as CompactFinancialsShardPayload;
    if (!payload || typeof payload !== 'object' || !payload.items) {
      return false;
    }
    updateSyncStamps({
      financials_last_sync: payload.financials_last_sync,
      generated_at: payload.generated_at,
    });
    if (pendingWrite) {
      storeStaticCache(
        pendingWrite.url,
        pendingWrite.domain,
        pendingWrite.responseClone,
        payload.financials_last_sync || payload.generated_at || undefined,
      );
    }
    const decoded = decodeCompactFinancialsShard(payload);
    for (const [sym, rec] of decoded.entries()) {
      financialsRecordCache.set(sym, rec);
    }
    loadedFinancialsShards.add(shardId);
    return true;
  })();

  financialsShardPromises.set(shardId, promise);
  promise.catch(() => {
    if (financialsShardPromises.get(shardId) === promise) {
      financialsShardPromises.delete(shardId);
    }
  });
  return promise;
}

export async function getFinancialsForSymbol(
  symbol: string,
  options?: StaticFetchOptions,
): Promise<FinancialStatementsRecord | null> {
  const canonical = resolveSymbolName(symbol);
  const hit = financialsRecordCache.get(canonical);
  if (hit) return hit;
  if (financialsBundleCache) {
    return financialsBySymbolCache?.get(canonical) ?? null;
  }

  if (!financialsShardsUnavailable) {
    const shardId = financialsShardId(canonical);
    try {
      const ok = await loadFinancialsShard(shardId, options);
      if (ok) {
        return financialsRecordCache.get(canonical) ?? null;
      }
    } catch {
      // Fall through to monolithic financials.json fallback
    }
  }

  const bySymbol = await getFinancialsBySymbol();
  return bySymbol.get(canonical) ?? null;
}

export function prefetchFinancialsForSymbol(
  symbol: string,
): Promise<FinancialStatementsRecord | null> {
  return getFinancialsForSymbol(symbol, { priority: 'low' }).catch(() => null);
}

async function readAndMaybeDecompressGzip(res: Response): Promise<ArrayBuffer> {
  const contentType = (res.headers.get('content-type') ?? '').toLowerCase();
  if (
    contentType.includes('text/html') ||
    contentType.includes('application/json') ||
    contentType.includes('text/plain')
  ) {
    throw new Error(`Unexpected content-type for binary asset: ${contentType}`);
  }

  if (res.body && typeof DecompressionStream === 'function') {
    const reader = res.body.getReader();
    let head: Uint8Array<ArrayBuffer> = new Uint8Array(0);
    let streamDone = false;
    try {
      while (head.byteLength < 2) {
        const next = await reader.read();
        if (next.done) {
          streamDone = true;
          break;
        }
        if (next.value && next.value.byteLength > 0) {
          if (head.byteLength === 0) {
            head = next.value;
          } else {
            const merged = new Uint8Array(head.byteLength + next.value.byteLength);
            merged.set(head, 0);
            merged.set(next.value, head.byteLength);
            head = merged;
          }
        }
      }
    } catch (err) {
      void reader.cancel(err).catch(() => undefined);
      throw err;
    }
    if (head.byteLength === 0) {
      return new ArrayBuffer(0);
    }
    const isGzip = head.byteLength >= 2 && head[0] === 0x1f && head[1] === 0x8b;
    const combinedStream = new ReadableStream<BufferSource>({
      start(controller) {
        controller.enqueue(head);
        if (streamDone) {
          controller.close();
        }
      },
      async pull(controller) {
        while (true) {
          const { done, value } = await reader.read();
          if (done) {
            controller.close();
            return;
          }
          if (value && value.byteLength > 0) {
            controller.enqueue(value);
            return;
          }
        }
      },
      cancel(reason) {
        return reader.cancel(reason);
      },
    });
    if (isGzip) {
      return new Response(
        combinedStream.pipeThrough(new DecompressionStream('gzip')),
      ).arrayBuffer();
    }
    return new Response(combinedStream).arrayBuffer();
  }

  const rawBuf = await res.arrayBuffer();
  const bytes = new Uint8Array(rawBuf);
  if (
    typeof DecompressionStream === 'function' &&
    bytes.byteLength >= 2 &&
    bytes[0] === 0x1f &&
    bytes[1] === 0x8b
  ) {
    return new Response(
      new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip')),
    ).arrayBuffer();
  }
  return rawBuf;
}

export function decodeOhlcvV2(buf: ArrayBuffer): Float32Array | null {
  if (buf.byteLength < 16) return null;
  const bytes = new Uint8Array(buf);
  if (bytes[0] !== 0x4e || bytes[1] !== 0x50 || bytes[2] !== 0x56 || bytes[3] !== 0x32) {
    return null;
  }
  const dv = new DataView(buf);
  const version = dv.getUint32(4, true);
  if (version !== 2) return null;
  const totalBars = dv.getUint32(8, true);
  const numSymbols = dv.getUint32(12, true);
  const base = 16 + numSymbols * 4;
  if (buf.byteLength !== base + totalBars * 20) return null;
  if (totalBars === 0) return new Float32Array(0);

  let countSum = 0;
  for (let s = 0; s < numSymbols; s += 1) {
    countSum += dv.getUint32(16 + s * 4, true);
  }
  if (countSum !== totalBars) return null;

  const n = totalBars;
  const volBytes = new Uint8Array(n * 4);
  const v0 = base + 16 * n;
  const v1 = v0 + n;
  const v2 = v1 + n;
  const v3 = v2 + n;
  for (let i = 0; i < n; i += 1) {
    const o4 = i * 4;
    volBytes[o4] = bytes[v0 + i];
    volBytes[o4 + 1] = bytes[v1 + i];
    volBytes[o4 + 2] = bytes[v2 + i];
    volBytes[o4 + 3] = bytes[v3 + i];
  }
  const volF32 = new Float32Array(volBytes.buffer);

  const d0p0 = base;
  const d0p1 = base + n;
  const d0p2 = base + 2 * n;
  const d0p3 = base + 3 * n;
  const d1p0 = base + 4 * n;
  const d1p1 = base + 5 * n;
  const d1p2 = base + 6 * n;
  const d1p3 = base + 7 * n;
  const d2p0 = base + 8 * n;
  const d2p1 = base + 9 * n;
  const d2p2 = base + 10 * n;
  const d2p3 = base + 11 * n;
  const d3p0 = base + 12 * n;
  const d3p1 = base + 13 * n;
  const d3p2 = base + 14 * n;
  const d3p3 = base + 15 * n;

  const out = new Float32Array(n * 5);
  let barIdx = 0;
  for (let s = 0; s < numSymbols; s += 1) {
    const count = dv.getUint32(16 + s * 4, true);
    let prevClose = 0;
    for (let k = 0; k < count; k += 1) {
      const i = barIdx;
      const d0 =
        bytes[d0p0 + i] |
        (bytes[d0p1 + i] << 8) |
        (bytes[d0p2 + i] << 16) |
        (bytes[d0p3 + i] << 24);
      const d1 =
        bytes[d1p0 + i] |
        (bytes[d1p1 + i] << 8) |
        (bytes[d1p2 + i] << 16) |
        (bytes[d1p3 + i] << 24);
      const d2 =
        bytes[d2p0 + i] |
        (bytes[d2p1 + i] << 8) |
        (bytes[d2p2 + i] << 16) |
        (bytes[d2p3 + i] << 24);
      const d3 =
        bytes[d3p0 + i] |
        (bytes[d3p1 + i] << 8) |
        (bytes[d3p2 + i] << 16) |
        (bytes[d3p3 + i] << 24);

      const oInt = k === 0 ? d0 : prevClose + d0;
      const cInt = oInt + d3;
      const hiOc = oInt > cInt ? oInt : cInt;
      const loOc = oInt < cInt ? oInt : cInt;
      const hInt = hiOc + d1;
      const lInt = loOc - d2;
      prevClose = cInt;

      const outOff = i * 5;
      out[outOff] = oInt / 100;
      out[outOff + 1] = hInt / 100;
      out[outOff + 2] = lInt / 100;
      out[outOff + 3] = cInt / 100;
      out[outOff + 4] = volF32[i];
      barIdx += 1;
    }
  }
  return out;
}

async function fetchRawOhlcvBin(
  baseUrl: string,
  tfKey: string,
  timeframe: Timeframe,
  priority?: FetchPriority,
): Promise<{ floats: Float32Array; pendingWrite?: PendingCacheWrite }> {
  const url = `${baseUrl}/ohlcv_${tfKey}.bin`;
  const { response, pendingWrite } = await fetchCachedOrNetwork(url, 'bhavcopy', priority);
  if (!response.ok) {
    throw new Error(`Failed to load ${timeframe} static OHLCV binary (${response.status})`);
  }
  const buf = await response.arrayBuffer();
  return { floats: new Float32Array(buf), pendingWrite };
}

async function fetchOhlcvBinary(
  baseUrl: string,
  tfKey: string,
  timeframe: Timeframe,
  priority?: FetchPriority,
): Promise<{ floats: Float32Array; fromGz: boolean; pendingWrite?: PendingCacheWrite }> {
  if (typeof DecompressionStream === 'function') {
    // 1. Prefer compact v2 delta-paise byte-shuffled binary (~33% smaller over the wire)
    try {
      const v2Url = `${baseUrl}/ohlcv_${tfKey}_v2.bin.gz`;
      const { response: v2Res, pendingWrite } = await fetchCachedOrNetwork(
        v2Url,
        'bhavcopy',
        priority,
      );
      if (v2Res.ok) {
        const decompressed = await readAndMaybeDecompressGzip(v2Res);
        const decoded = decodeOhlcvV2(decompressed);
        if (decoded !== null) {
          return { floats: decoded, fromGz: true, pendingWrite };
        }
      }
    } catch {
      // Fall back to v1 gzipped binary below
    }

    // 2. Fallback to v1 gzipped Float32 binary
    try {
      const gzUrl = `${baseUrl}/ohlcv_${tfKey}.bin.gz`;
      const { response: gzRes, pendingWrite } = await fetchCachedOrNetwork(
        gzUrl,
        'bhavcopy',
        priority,
      );
      if (gzRes.ok) {
        const decompressed = await readAndMaybeDecompressGzip(gzRes);
        if (decompressed.byteLength > 0 && decompressed.byteLength % 4 === 0) {
          return { floats: new Float32Array(decompressed), fromGz: true, pendingWrite };
        }
      }
    } catch {
      // Fall back to uncompressed .bin below
    }
  }

  const raw = await fetchRawOhlcvBin(baseUrl, tfKey, timeframe, priority);
  return {
    floats: raw.floats,
    fromGz: false,
    pendingWrite: raw.pendingWrite,
  };
}

export async function loadTimeframeBundle(
  timeframe: Timeframe,
  options?: StaticFetchOptions,
): Promise<LoadedTimeframeBundle> {
  const existing = tfPromises.get(timeframe);
  if (existing) return existing;

  const promise = (async () => {
    const priority = options?.priority ?? 'auto';
    const tfKey = timeframe.toLowerCase();
    const baseUrl = staticDataBaseUrl();
    const tfUrl = `${baseUrl}/tf_${tfKey}.json`;
    await ensureActiveStampForCache('bhavcopy');
    const [meta, tfFetch, binResult] = await Promise.all([
      loadMeta(options),
      fetchCachedOrNetwork(tfUrl, 'bhavcopy', priority),
      fetchOhlcvBinary(baseUrl, tfKey, timeframe, priority),
    ]);

    const tfRes = tfFetch.response;
    if (!tfRes.ok) {
      throw new Error(`Failed to load ${timeframe} static index (${tfRes.status})`);
    }

    const tfJson = (await tfRes.json()) as StaticTimeframeJson;
    if (tfFetch.pendingWrite) {
      storeStaticCache(
        tfFetch.pendingWrite.url,
        tfFetch.pendingWrite.domain,
        tfFetch.pendingWrite.responseClone,
      );
    }

    const stride = tfJson.stride || 5;
    const expectedFloats = (tfJson.total_bars || 0) * stride;
    let floats = binResult.floats;
    if (binResult.fromGz && expectedFloats > 0 && floats.length !== expectedFloats) {
      const rawFallback = await fetchRawOhlcvBin(baseUrl, tfKey, timeframe, priority);
      floats = rawFallback.floats;
      if (rawFallback.pendingWrite) {
        storeStaticCache(
          rawFallback.pendingWrite.url,
          rawFallback.pendingWrite.domain,
          rawFallback.pendingWrite.responseClone,
        );
      }
    } else if (binResult.pendingWrite) {
      storeStaticCache(
        binResult.pendingWrite.url,
        binResult.pendingWrite.domain,
        binResult.pendingWrite.responseClone,
      );
    }

    const weights = tfJson.base_weights || [0.55, 0.25, 0.2];
    const factorKeys = tfJson.factor_keys?.length ? tfJson.factor_keys : [...FACTOR_KEYS];
    const tagKeys = tfJson.tag_keys?.length ? tfJson.tag_keys : [...TAG_KEYS];
    const timesTable = tfJson.times;

    const metaMap = new Map<string, StaticUniverseMeta>();
    for (const u of meta.universe) {
      metaMap.set(u.symbol, u);
    }

    const symbols: string[] = [];
    const symbolToIdx = new Map<string, number>();
    const entries: LoadedSymbolData[] = [];

    for (const rec of tfJson.symbols) {
      const count = rec.count;
      if (count < 2) continue;

      const baseFloatIdx = rec.offset * stride;
      const barSlice = floats.subarray(baseFloatIdx, baseFloatIdx + count * stride);
      const timeRuns = rec.time_runs;

      let timesCache: Array<string | number> | null = null;
      let openCache: Float64Array | null = null;
      let highCache: Float64Array | null = null;
      let lowCache: Float64Array | null = null;
      let closeCache: Float64Array | null = null;
      let volumeCache: Float64Array | null = null;

      let trajUnitCache: Float64Array | null = null;
      let morphUnitCache: Float64Array | null = null;
      let regimeRawCache: Float64Array | null = null;
      let regimeUnitCache: Float64Array | null = null;
      let baseVectorCache: Float64Array | null = null;
      let baseUnitCache: Float64Array | null = null;

      const rawTraj = rec.traj;
      const rawMorph = rec.morph;
      const rawRegime = rec.regime;

      const getTrajUnit = (): Float64Array => {
        if (trajUnitCache === null) trajUnitCache = l2Normalize(rawTraj);
        return trajUnitCache;
      };
      const getMorphUnit = (): Float64Array => {
        if (morphUnitCache === null) morphUnitCache = l2Normalize(rawMorph);
        return morphUnitCache;
      };
      const getRegimeRaw = (): Float64Array => {
        if (regimeRawCache === null) regimeRawCache = Float64Array.from(rawRegime);
        return regimeRawCache;
      };
      const getRegimeUnit = (): Float64Array => {
        if (regimeUnitCache === null) regimeUnitCache = l2Normalize(getRegimeRaw());
        return regimeUnitCache;
      };
      const getBaseVector = (): Float64Array => {
        if (baseVectorCache === null) {
          const tu = getTrajUnit();
          const mu = getMorphUnit();
          const ru = getRegimeUnit();
          const bv = new Float64Array(tu.length + mu.length + ru.length);
          let cursor = 0;
          for (let i = 0; i < tu.length; i += 1) bv[cursor++] = tu[i] * weights[0];
          for (let i = 0; i < mu.length; i += 1) bv[cursor++] = mu[i] * weights[1];
          for (let i = 0; i < ru.length; i += 1) bv[cursor++] = ru[i] * weights[2];
          baseVectorCache = bv;
        }
        return baseVectorCache;
      };
      const getBaseUnit = (): Float64Array => {
        if (baseUnitCache === null) baseUnitCache = l2Normalize(getBaseVector());
        return baseUnitCache;
      };

      const extractCol = (colOffset: number): Float64Array => {
        const arr = new Float64Array(count);
        for (let i = 0; i < count; i += 1) {
          arr[i] = barSlice[i * stride + colOffset];
        }
        return arr;
      };

      const uMeta = metaMap.get(rec.symbol);
      const sector = uMeta?.sector ?? 'Unknown';
      const industry = uMeta?.industry ?? sector;
      const assetType: AssetType = uMeta?.asset_type ?? 'stock';
      const name = uMeta?.name ?? rec.symbol;

      const factorScores: Record<string, number> = {};
      const factorVec = new Float64Array(FACTOR_KEYS.length);
      for (let i = 0; i < factorKeys.length; i += 1) {
        factorScores[factorKeys[i]] = rec.factors[i] ?? 0.5;
      }

      const candleTags: Record<string, number> = {};
      for (let i = 0; i < tagKeys.length; i += 1) {
        candleTags[tagKeys[i]] = rec.tags[i] ?? 0;
      }

      const entry: LoadedSymbolData = {
        symbol: rec.symbol,
        name,
        sector,
        industry,
        assetType,
        timeframe,
        windowEnd: rec.window_end,
        lastClose: rec.last_close,
        prevClose: rec.prev_close,
        changePct: rec.change_pct,
        high52w: rec.high_52w,
        low52w: rec.low_52w,
        near52wHighPct: rec.near_52w_high_pct,
        hasVolume: rec.has_volume,
        atr: rec.atr,
        atrPct: rec.atr_pct,
        count,
        offset: rec.offset,
        get times(): Array<string | number> {
          if (timesCache === null) {
            timesCache = expandTimeRuns(timesTable, timeRuns, count);
          }
          return timesCache;
        },
        get open(): Float64Array {
          if (openCache === null) openCache = extractCol(0);
          return openCache;
        },
        get high(): Float64Array {
          if (highCache === null) highCache = extractCol(1);
          return highCache;
        },
        get low(): Float64Array {
          if (lowCache === null) lowCache = extractCol(2);
          return lowCache;
        },
        get close(): Float64Array {
          if (closeCache === null) closeCache = extractCol(3);
          return closeCache;
        },
        get volume(): Float64Array {
          if (volumeCache === null) volumeCache = extractCol(4);
          return volumeCache;
        },
        atrSeries: undefined,
        get trajUnit(): Float64Array {
          return getTrajUnit();
        },
        get morphUnit(): Float64Array {
          return getMorphUnit();
        },
        get regimeUnit(): Float64Array {
          return getRegimeUnit();
        },
        get regimeRaw(): Float64Array {
          return getRegimeRaw();
        },
        get baseVector(): Float64Array {
          return getBaseVector();
        },
        get baseUnit(): Float64Array {
          return getBaseUnit();
        },
        factorVec,
        factorScores,
        candleTags,
      };

      if (factorKeys.length < FACTOR_KEYS.length) {
        computeMissingSubtleFactors(
          entry.open,
          entry.high,
          entry.low,
          entry.close,
          rec.atr,
          factorScores,
        );
      }
      for (let i = 0; i < FACTOR_KEYS.length; i += 1) {
        factorVec[i] = factorScores[FACTOR_KEYS[i]] ?? 0.5;
      }

      const entryIdx = entries.length;
      symbols.push(rec.symbol);
      symbolToIdx.set(rec.symbol, entryIdx);
      entries.push(entry);
    }

    return {
      timeframe,
      symbols,
      symbolToIdx,
      entries,
      indicatorCache: new Map(),
      interMaCache: new Map(),
    };
  })();

  tfPromises.set(timeframe, promise);
  promise.catch(() => {
    tfPromises.delete(timeframe);
  });
  return promise;
}

export function prefetchTimeframeBundle(
  tf: Timeframe,
): Promise<LoadedTimeframeBundle | null> {
  return loadTimeframeBundle(tf, { priority: 'low' }).catch(() => null);
}

export function extractCandleBars(
  entry: LoadedSymbolData,
  tailBars?: number,
): CandleBar[] {
  const total = entry.count;
  const start = tailBars && tailBars > 0 ? Math.max(0, total - tailBars) : 0;
  const times = entry.times;
  const open = entry.open;
  const high = entry.high;
  const low = entry.low;
  const close = entry.close;
  const volume = entry.volume;
  const bars: CandleBar[] = [];
  for (let i = start; i < total; i += 1) {
    bars.push({
      time: times[i],
      open: Math.round(open[i] * 100) / 100,
      high: Math.round(high[i] * 100) / 100,
      low: Math.round(low[i] * 100) / 100,
      close: Math.round(close[i] * 100) / 100,
      volume: Math.round(volume[i] * 100) / 100,
    });
  }
  return bars;
}
