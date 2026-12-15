import type {
  AssetType,
  CandleBar,
  HealthResponse,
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

export interface StaticMetaJson {
  version: number;
  generated_at: string;
  health: HealthResponse & { static_mode?: boolean };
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

let metaPromise: Promise<StaticMetaJson> | null = null;
let metaBySymbolCache: Map<string, StaticUniverseMeta> | null = null;
const tfPromises = new Map<Timeframe, Promise<LoadedTimeframeBundle>>();

function staticDataBaseUrl(): string {
  const base = import.meta.env.BASE_URL || '/';
  const normalized = base.endsWith('/') ? base : `${base}/`;
  return `${normalized}static-data`;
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
  if (trimmed.endsWith('.NS')) return trimmed.slice(0, -3);
  return trimmed;
}

export async function loadMeta(): Promise<StaticMetaJson> {
  if (!metaPromise) {
    metaPromise = fetch(`${staticDataBaseUrl()}/meta.json`).then(async (res) => {
      if (!res.ok) {
        throw new Error(`Failed to load static market metadata (${res.status})`);
      }
      const data = (await res.json()) as StaticMetaJson;
      const map = new Map<string, StaticUniverseMeta>();
      for (const item of data.universe) {
        map.set(item.symbol, item);
      }
      metaBySymbolCache = map;
      return data;
    });
  }
  return metaPromise;
}

export async function getMetaBySymbol(): Promise<Map<string, StaticUniverseMeta>> {
  if (!metaBySymbolCache) {
    await loadMeta();
  }
  return metaBySymbolCache ?? new Map();
}

export async function loadTimeframeBundle(timeframe: Timeframe): Promise<LoadedTimeframeBundle> {
  const existing = tfPromises.get(timeframe);
  if (existing) return existing;

  const promise = (async () => {
    const tfKey = timeframe.toLowerCase();
    const baseUrl = staticDataBaseUrl();
    const [meta, tfRes, binRes] = await Promise.all([
      loadMeta(),
      fetch(`${baseUrl}/tf_${tfKey}.json`),
      fetch(`${baseUrl}/ohlcv_${tfKey}.bin`),
    ]);

    if (!tfRes.ok) {
      throw new Error(`Failed to load ${timeframe} static index (${tfRes.status})`);
    }
    if (!binRes.ok) {
      throw new Error(`Failed to load ${timeframe} static OHLCV binary (${binRes.status})`);
    }

    const [tfJson, binBuf] = await Promise.all([
      tfRes.json() as Promise<StaticTimeframeJson>,
      binRes.arrayBuffer(),
    ]);

    const floats = new Float32Array(binBuf);
    const stride = tfJson.stride || 5;
    const weights = tfJson.base_weights || [0.55, 0.25, 0.2];
    const factorKeys = tfJson.factor_keys?.length ? tfJson.factor_keys : [...FACTOR_KEYS];
    const tagKeys = tfJson.tag_keys?.length ? tfJson.tag_keys : [...TAG_KEYS];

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

      const open = new Float64Array(count);
      const high = new Float64Array(count);
      const low = new Float64Array(count);
      const close = new Float64Array(count);
      const volume = new Float64Array(count);

      const baseFloatIdx = rec.offset * stride;
      for (let i = 0; i < count; i += 1) {
        const idx = baseFloatIdx + i * stride;
        open[i] = floats[idx];
        high[i] = floats[idx + 1];
        low[i] = floats[idx + 2];
        close[i] = floats[idx + 3];
        volume[i] = floats[idx + 4];
      }

      const times = expandTimeRuns(tfJson.times, rec.time_runs, count);
      const uMeta = metaMap.get(rec.symbol);
      const sector = uMeta?.sector ?? 'Unknown';
      const industry = uMeta?.industry ?? sector;
      const assetType: AssetType = uMeta?.asset_type ?? 'stock';
      const name = uMeta?.name ?? rec.symbol;

      const trajUnit = l2Normalize(rec.traj);
      const morphUnit = l2Normalize(rec.morph);
      const regimeRaw = Float64Array.from(rec.regime);
      const regimeUnit = l2Normalize(regimeRaw);

      const baseLen = trajUnit.length + morphUnit.length + regimeUnit.length;
      const baseVector = new Float64Array(baseLen);
      let cursor = 0;
      for (let i = 0; i < trajUnit.length; i += 1) {
        baseVector[cursor++] = trajUnit[i] * weights[0];
      }
      for (let i = 0; i < morphUnit.length; i += 1) {
        baseVector[cursor++] = morphUnit[i] * weights[1];
      }
      for (let i = 0; i < regimeUnit.length; i += 1) {
        baseVector[cursor++] = regimeUnit[i] * weights[2];
      }
      const baseUnit = l2Normalize(baseVector);

      const factorScores: Record<string, number> = {};
      const factorVec = new Float64Array(FACTOR_KEYS.length);
      for (let i = 0; i < factorKeys.length; i += 1) {
        factorScores[factorKeys[i]] = rec.factors[i] ?? 0.5;
      }
      if (factorKeys.length < FACTOR_KEYS.length) {
        computeMissingSubtleFactors(open, high, low, close, rec.atr, factorScores);
      }
      for (let i = 0; i < FACTOR_KEYS.length; i += 1) {
        factorVec[i] = factorScores[FACTOR_KEYS[i]] ?? 0.5;
      }

      const candleTags: Record<string, number> = {};
      for (let i = 0; i < tagKeys.length; i += 1) {
        candleTags[tagKeys[i]] = rec.tags[i] ?? 0;
      }

      const entryIdx = entries.length;
      symbols.push(rec.symbol);
      symbolToIdx.set(rec.symbol, entryIdx);
      entries.push({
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
        times,
        open,
        high,
        low,
        close,
        volume,
        trajUnit,
        morphUnit,
        regimeUnit,
        regimeRaw,
        baseVector,
        baseUnit,
        factorVec,
        factorScores,
        candleTags,
      });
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

export function extractCandleBars(
  entry: LoadedSymbolData,
  tailBars?: number,
): CandleBar[] {
  const total = entry.count;
  const start = tailBars && tailBars > 0 ? Math.max(0, total - tailBars) : 0;
  const bars: CandleBar[] = [];
  for (let i = start; i < total; i += 1) {
    bars.push({
      time: entry.times[i],
      open: Math.round(entry.open[i] * 100) / 100,
      high: Math.round(entry.high[i] * 100) / 100,
      low: Math.round(entry.low[i] * 100) / 100,
      close: Math.round(entry.close[i] * 100) / 100,
      volume: Math.round(entry.volume[i] * 100) / 100,
    });
  }
  return bars;
}
