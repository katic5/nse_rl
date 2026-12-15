import type {
  IndicatorConfig,
  SimilarMatch,
  SimilarRequest,
  SimilarResponse,
} from '../types/api';
import {
  getCanonicalIndicatorId,
  getIndicatorLabel,
  normalizeIndicator,
} from '../lib/indicators';
import {
  EPS,
  extractCandleBars,
  type LoadedSymbolData,
  type LoadedTimeframeBundle,
} from './loader';
import {
  buildMiniIndicators,
  computeBollingerFeature,
  computeEmaFeature,
  computeMacdFeature,
  computeRsiFeature,
  computeSmaFeature,
  getOrComputeAtr,
  roundDec,
} from './indicators';
import { lookupCurrentFeedback } from './storage';
import { isCloudSessionActive, lookupCloudFeedback } from '../firebase/firestoreStore';

const BENCHMARK_FALLBACK_INDICES = [
  'NIFTY BANK',
  'SENSEX',
  'NIFTY SMLCAP 50',
  'NIFTY 50',
] as const;

const DEFAULT_SOFT_FLOOR = 48.0;

interface NormalizedIndSpec {
  id: string;
  type: 'sma' | 'ema' | 'volume' | 'rsi' | 'macd' | 'bb';
  params: Record<string, number | string>;
  label: string;
  config: IndicatorConfig;
}

export interface IndicatorSemanticFeature {
  id: string;
  type: string;
  label: string;
  vector: Float64Array;
  tags: Record<string, number>;
  valid: boolean;
}

interface IndicatorFeatureBundle {
  perIndicator: Map<string, IndicatorSemanticFeature>;
  interMaPairs: Map<string, IndicatorSemanticFeature>;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function sigmoid(x: number): number {
  const c = clamp(x, -30.0, 30.0);
  return 1.0 / (1.0 + Math.exp(-c));
}

function safeTanh(x: number): number {
  return Math.tanh(clamp(x, -20.0, 20.0));
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);
}

function dot(a: Float64Array, b: Float64Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i += 1) s += a[i] * b[i];
  return s;
}

function norm(a: Float64Array): number {
  return Math.sqrt(dot(a, a));
}

function cosine01(u: Float64Array, v: Float64Array): number {
  const nu = norm(u);
  const nv = norm(v);
  if (nu <= EPS || nv <= EPS) return 0.5;
  const cos = clamp(dot(u, v) / (nu * nv), -1.0, 1.0);
  return 0.5 * (cos + 1.0);
}

function normalizeSpecs(activeIndicators: IndicatorConfig[] | undefined): NormalizedIndSpec[] {
  if (!activeIndicators || activeIndicators.length === 0) return [];
  const seen = new Set<string>();
  const out: NormalizedIndSpec[] = [];
  for (let idx = 0; idx < activeIndicators.length; idx += 1) {
    const raw = activeIndicators[idx];
    if (raw.visible === false) continue;
    const cfg = normalizeIndicator(raw, idx);
    const id = getCanonicalIndicatorId(cfg);
    if (seen.has(id)) continue;
    seen.add(id);
    out.push({
      id,
      type: cfg.type,
      params: { ...cfg.params },
      label: getIndicatorLabel(cfg),
      config: cfg,
    });
  }
  return out;
}

// ---------------------------------------------------------------------------
// Semantic Indicator Feature Extractors (matches backend/engine/features.py)
// ---------------------------------------------------------------------------

function extractSingleMaFeature(
  entry: LoadedSymbolData,
  ind: NormalizedIndSpec,
): { feat: IndicatorSemanticFeature; series: Float64Array } {
  const c = entry.close;
  const h = entry.high;
  const lo = entry.low;
  const atrArr = getOrComputeAtr(entry);
  const n = entry.count;
  const period = Math.max(2, Math.round(Number(ind.params.period ?? 20)));

  const ma = ind.type === 'sma' ? computeSmaFeature(c, period) : computeEmaFeature(c, period);
  const atrNow = Math.max(atrArr[n - 1], EPS);

  const idx3 = Math.max(0, n - 4);
  const idx7 = Math.max(0, n - 8);
  const dist0 = (c[n - 1] - ma[n - 1]) / atrNow;
  const dist3 = (c[idx3] - ma[idx3]) / Math.max(atrArr[idx3], EPS);
  const dist7 = (c[idx7] - ma[idx7]) / Math.max(atrArr[idx7], EPS);

  const aboveRegime = safeTanh(dist0 / 0.6);

  const look = Math.min(n - 1, 5);
  let minPrevDiff = dist0;
  let maxPrevDiff = dist0;
  if (look >= 1) {
    minPrevDiff = Infinity;
    maxPrevDiff = -Infinity;
    for (let i = n - look - 1; i < n - 1; i += 1) {
      const d = (c[i] - ma[i]) / atrNow;
      if (d < minPrevDiff) minPrevDiff = d;
      if (d > maxPrevDiff) maxPrevDiff = d;
    }
  }

  const crossUp =
    sigmoid((dist0 - 0.05) / 0.28) *
    sigmoid((0.2 - minPrevDiff) / 0.32) *
    sigmoid((dist0 - minPrevDiff - 0.35) / 0.35);

  const crossDown =
    sigmoid((-dist0 - 0.05) / 0.28) *
    sigmoid((maxPrevDiff + 0.2) / 0.32) *
    sigmoid((maxPrevDiff - dist0 - 0.35) / 0.35);

  const supWin = Math.min(n, 5);
  let minLowGap = Infinity;
  let minLowToMa = Infinity;
  let minHighGap = Infinity;
  let maxHighToMa = -Infinity;

  for (let i = n - supWin; i < n; i += 1) {
    const lGap = (lo[i] - ma[i]) / atrNow;
    const hGap = (h[i] - ma[i]) / atrNow;
    if (Math.abs(lGap) < minLowGap) minLowGap = Math.abs(lGap);
    if (lGap < minLowToMa) minLowToMa = lGap;
    if (Math.abs(hGap) < minHighGap) minHighGap = Math.abs(hGap);
    if (hGap > maxHighToMa) maxHighToMa = hGap;
  }

  const lowTouchedZone =
    sigmoid((0.85 - minLowGap) / 0.28) * sigmoid((minLowToMa + 0.95) / 0.3);
  const closeHoldsAbove =
    sigmoid((dist0 + 0.05) / 0.25) * sigmoid((1.95 - dist0) / 0.48);

  const priorWin = Math.min(n, 8);
  let aboveCount = 0;
  let belowCount = 0;
  for (let i = n - priorWin; i < n; i += 1) {
    if (c[i] >= ma[i] - 0.25 * atrNow) aboveCount += 1;
    if (c[i] <= ma[i] + 0.25 * atrNow) belowCount += 1;
  }
  const priorAboveFrac = aboveCount / priorWin;
  const priorBelowFrac = belowCount / priorWin;

  const supportScore = clamp(
    lowTouchedZone * closeHoldsAbove * (0.45 + 0.55 * priorAboveFrac) * (1.0 - 0.55 * crossUp),
    0.0,
    1.0,
  );

  const highTouchedZone =
    sigmoid((0.85 - minHighGap) / 0.28) * sigmoid((0.95 - maxHighToMa) / 0.3);
  const closeHoldsBelow =
    sigmoid((-dist0 + 0.05) / 0.25) * sigmoid((1.95 + dist0) / 0.48);

  const resistanceScore = clamp(
    highTouchedZone * closeHoldsBelow * (0.45 + 0.55 * priorBelowFrac) * (1.0 - 0.55 * crossDown),
    0.0,
    1.0,
  );

  const sLook = Math.min(n - 1, 5);
  const maSlope =
    sLook >= 1
      ? safeTanh(((ma[n - 1] - ma[n - 1 - sLook]) / (sLook * atrNow + EPS)) * 3.2)
      : 0.0;

  const vector = Float64Array.from([
    safeTanh(dist0 / 2.5) * 1.2,
    safeTanh(dist3 / 2.5) * 0.8,
    safeTanh(dist7 / 2.5) * 0.6,
    aboveRegime * 1.1,
    crossUp * 2.2,
    crossDown * 2.2,
    supportScore * 2.2,
    resistanceScore * 2.0,
    maSlope * 1.1,
  ]);

  return {
    feat: {
      id: ind.id,
      type: ind.type,
      label: ind.label,
      vector,
      tags: {
        dist_atr: dist0,
        above_regime: aboveRegime,
        cross_up: crossUp,
        cross_down: crossDown,
        support: supportScore,
        resistance: resistanceScore,
        slope: maSlope,
      },
      valid: true,
    },
    series: ma,
  };
}

function extractInterMaFeature(
  fastInd: NormalizedIndSpec,
  fastMa: Float64Array,
  slowInd: NormalizedIndSpec,
  slowMa: Float64Array,
  atrArr: Float64Array,
): IndicatorSemanticFeature {
  const n = fastMa.length;
  const atrNow = Math.max(atrArr[n - 1], EPS);
  const diffNow = (fastMa[n - 1] - slowMa[n - 1]) / atrNow;
  const look = Math.min(n - 1, 6);
  const diffPrev =
    look >= 1
      ? (fastMa[n - 1 - look] - slowMa[n - 1 - look]) / Math.max(atrArr[n - 1 - look], EPS)
      : diffNow;

  const alignment = safeTanh(diffNow / 0.8);
  const spread = safeTanh(diffNow / 3.0);
  const spreadDelta = safeTanh((diffNow - diffPrev) / 1.2);

  const cLook = Math.min(n - 1, 8);
  let goldenCross = 0.0;
  let deathCross = 0.0;
  if (cLook >= 1) {
    let minPrev = Infinity;
    let maxPrev = -Infinity;
    for (let i = n - cLook - 1; i < n - 1; i += 1) {
      const d = (fastMa[i] - slowMa[i]) / atrNow;
      if (d < minPrev) minPrev = d;
      if (d > maxPrev) maxPrev = d;
    }
    goldenCross = sigmoid((diffNow - 0.02) / 0.25) * sigmoid((-minPrev + 0.08) / 0.25);
    deathCross = sigmoid((-diffNow - 0.02) / 0.25) * sigmoid((maxPrev + 0.08) / 0.25);
  }

  return {
    id: `pair:${fastInd.id}:${slowInd.id}`,
    type: 'inter_ma',
    label: `${fastInd.label}/${slowInd.label}`,
    vector: Float64Array.from([
      alignment * 2.2,
      spread * 1.2,
      spreadDelta * 1.0,
      goldenCross * 1.8,
      deathCross * 1.8,
    ]),
    tags: {
      fast_label: 1.0,
      diff_atr: diffNow,
      alignment,
      spread_delta: spreadDelta,
      golden_cross: goldenCross,
      death_cross: deathCross,
    },
    valid: true,
  };
}

function extractRsiFeature(
  entry: LoadedSymbolData,
  ind: NormalizedIndSpec,
): IndicatorSemanticFeature {
  const n = entry.count;
  const period = Math.max(2, Math.round(Number(ind.params.period ?? 14)));
  const rsi = computeRsiFeature(entry.close, period);
  const rsiNow = rsi[n - 1];
  const avgLen = Math.min(n, 3);
  let sum3 = 0;
  for (let i = n - avgLen; i < n; i += 1) sum3 += rsi[i];
  const rsiAvg3 = sum3 / avgLen;
  const rsiSlope = safeTanh((rsi[n - 1] - rsi[Math.max(0, n - 6)]) / 14.0);

  const overbought80 = sigmoid((rsiNow - 80.0) / 2.8);
  const overbought70 = sigmoid((rsiNow - 70.0) / 3.8);
  const bull55 = sigmoid((rsiNow - 55.0) / 6.0);
  const oversold30 = sigmoid((30.0 - rsiNow) / 3.8);
  const oversold20 = sigmoid((20.0 - rsiNow) / 2.8);

  return {
    id: ind.id,
    type: 'rsi',
    label: ind.label,
    vector: Float64Array.from([
      rsiNow / 100.0,
      rsiAvg3 / 100.0,
      overbought80,
      overbought70,
      bull55,
      oversold30,
      oversold20,
      rsiSlope,
    ]),
    tags: {
      rsi: rsiNow,
      rsi_avg3: rsiAvg3,
      rsi_slope: rsiSlope,
      overbought_80: overbought80,
      overbought_70: overbought70,
      oversold_30: oversold30,
    },
    valid: true,
  };
}

function extractVolumeFeature(
  entry: LoadedSymbolData,
  ind: NormalizedIndSpec,
): IndicatorSemanticFeature {
  const v = entry.volume;
  const c = entry.close;
  const o = entry.open;
  const n = entry.count;
  const maPeriod = Math.max(5, Math.round(Number(ind.params.ma_period ?? 20)));

  if (!entry.hasVolume) {
    return {
      id: ind.id,
      type: 'volume',
      label: ind.label,
      vector: new Float64Array(8),
      tags: { has_volume: 0, rvol_3: 1, rvol_1: 1, surge: 0, dryup: 0, up_balance: 0 },
      valid: false,
    };
  }

  const baseStart = Math.max(0, n - maPeriod - 4);
  const baseEnd = Math.max(1, n - 4);
  const posBase: number[] = [];
  for (let i = baseStart; i < baseEnd; i += 1) {
    if (v[i] > 0) posBase.push(v[i]);
  }
  let volBase: number;
  if (posBase.length > 0) {
    volBase = median(posBase);
  } else {
    const winLen = Math.min(n, maPeriod);
    let s = 0;
    for (let i = n - winLen; i < n; i += 1) s += v[i];
    volBase = s / winLen;
  }
  volBase = Math.max(volBase, EPS);

  const rvol1 = v[n - 1] / volBase;
  const k3 = Math.min(n, 3);
  const k5 = Math.min(n, 5);
  let sum3 = 0;
  let max3 = 0;
  for (let i = n - k3; i < n; i += 1) {
    sum3 += v[i];
    if (v[i] > max3) max3 = v[i];
  }
  const rvol3 = sum3 / k3 / volBase;
  const rvolMax3 = max3 / volBase;

  let sum5 = 0;
  let upVol = 0;
  let downVol = 0;
  for (let i = n - k5; i < n; i += 1) {
    sum5 += v[i];
    if (c[i] >= o[i]) upVol += v[i];
    else downVol += v[i];
  }
  const rvol5 = sum5 / k5 / volBase;

  const peakRatio = Math.max(rvol3, rvol1 * 0.9);
  const surgeScore = sigmoid((peakRatio - 1.6) / 0.42);
  const dryupScore = sigmoid((0.75 - rvol3) / 0.18);
  const upBalance = (upVol - downVol) / Math.max(upVol + downVol, EPS);

  const pStart = Math.max(0, n - 15);
  const pEnd = Math.max(1, n - 5);
  let priorSum = 0;
  for (let i = pStart; i < pEnd; i += 1) priorSum += v[i];
  const prior10 = priorSum / Math.max(1, pEnd - pStart);
  const volTrend = safeTanh((sum5 / k5 - prior10) / volBase);

  return {
    id: ind.id,
    type: 'volume',
    label: ind.label,
    vector: Float64Array.from([
      Math.log1p(Math.min(rvol1, 12.0)),
      Math.log1p(Math.min(rvol3, 12.0)) * 1.4,
      Math.log1p(Math.min(rvol5, 12.0)),
      Math.log1p(Math.min(rvolMax3, 12.0)) * 1.2,
      surgeScore * 2.0,
      dryupScore * 1.8,
      upBalance * 1.1,
      volTrend * 1.1,
    ]),
    tags: {
      has_volume: 1.0,
      rvol_1: rvol1,
      rvol_3: rvol3,
      rvol_5: rvol5,
      surge: surgeScore,
      dryup: dryupScore,
      up_balance: upBalance,
    },
    valid: true,
  };
}

function extractMacdFeature(
  entry: LoadedSymbolData,
  ind: NormalizedIndSpec,
): IndicatorSemanticFeature {
  const c = entry.close;
  const atrArr = getOrComputeAtr(entry);
  const atrNow = Math.max(atrArr[entry.count - 1], EPS);
  const n = entry.count;
  const fast = Math.max(2, Math.round(Number(ind.params.fast ?? 12)));
  const slow = Math.max(fast + 1, Math.round(Number(ind.params.slow ?? 26)));
  const sig = Math.max(2, Math.round(Number(ind.params.signal ?? 9)));

  const { macd: macdLine, signal: signalLine, histogram: hist } = computeMacdFeature(
    c,
    fast,
    slow,
    sig,
  );
  const macdNorm = safeTanh(macdLine[n - 1] / (2.0 * atrNow));
  const histNorm = safeTanh(hist[n - 1] / atrNow);
  const aboveSignal = safeTanh((macdLine[n - 1] - signalLine[n - 1]) / (0.45 * atrNow));
  const aboveZero = safeTanh(macdLine[n - 1] / (0.65 * atrNow));

  const hPrev = hist[Math.max(0, n - 4)];
  const histSlope = safeTanh((hist[n - 1] - hPrev) / (0.65 * atrNow));

  const look = Math.min(n - 1, 4);
  let minPrevH = hist[n - 1] / atrNow;
  let maxPrevH = hist[n - 1] / atrNow;
  if (look >= 1) {
    minPrevH = Infinity;
    maxPrevH = -Infinity;
    for (let i = n - look - 1; i < n - 1; i += 1) {
      const hv = hist[i] / atrNow;
      if (hv < minPrevH) minPrevH = hv;
      if (hv > maxPrevH) maxPrevH = hv;
    }
  }

  const bullCross =
    sigmoid((hist[n - 1] / atrNow - 0.02) / 0.18) * sigmoid((-minPrevH + 0.05) / 0.18);
  const bearCross =
    sigmoid((-hist[n - 1] / atrNow - 0.02) / 0.18) * sigmoid((maxPrevH + 0.05) / 0.18);

  return {
    id: ind.id,
    type: 'macd',
    label: ind.label,
    vector: Float64Array.from([
      macdNorm,
      histNorm * 1.3,
      aboveSignal * 1.4,
      aboveZero * 1.2,
      histSlope * 1.2,
      bullCross * 2.0,
      bearCross * 2.0,
    ]),
    tags: {
      above_signal: aboveSignal,
      above_zero: aboveZero,
      hist_norm: histNorm,
      hist_slope: histSlope,
      bull_cross: bullCross,
      bear_cross: bearCross,
    },
    valid: true,
  };
}

function extractBbFeature(
  entry: LoadedSymbolData,
  ind: NormalizedIndSpec,
): IndicatorSemanticFeature {
  const n = entry.count;
  const period = Math.max(5, Math.round(Number(ind.params.period ?? 20)));
  const std = Math.max(0.5, Number(ind.params.std ?? ind.params.std_dev ?? 2.0));

  const { pctB, bandwidth } = computeBollingerFeature(entry.close, period, std);
  const pctBNow = clamp(pctB[n - 1], -0.5, 1.5);
  const pctBPrev = clamp(pctB[Math.max(0, n - 6)], -0.5, 1.5);
  const pctBDelta = safeTanh((pctBNow - pctBPrev) * 2.0);

  const bwStart = Math.max(0, n - 60);
  const bwHist: number[] = [];
  for (let i = bwStart; i < n; i += 1) bwHist.push(bandwidth[i]);
  const bwMed = Math.max(median(bwHist), EPS);
  const relBw = bandwidth[n - 1] / bwMed;
  const squeeze = sigmoid((0.76 - relBw) / 0.16);
  const upperBreak = sigmoid((pctBNow - 0.94) / 0.12);
  const lowerBreak = sigmoid((0.06 - pctBNow) / 0.12);

  return {
    id: ind.id,
    type: 'bb',
    label: ind.label,
    vector: Float64Array.from([
      (pctBNow - 0.5) * 2.0,
      pctBDelta,
      safeTanh((relBw - 1.0) * 1.5),
      squeeze * 1.8,
      upperBreak * 1.8,
      lowerBreak * 1.8,
    ]),
    tags: {
      pct_b: pctBNow,
      rel_bw: relBw,
      squeeze,
      upper_break: upperBreak,
      lower_break: lowerBreak,
    },
    valid: true,
  };
}

function extractIndicatorFeatureBundle(
  entry: LoadedSymbolData,
  specs: NormalizedIndSpec[],
): IndicatorFeatureBundle {
  const perIndicator = new Map<string, IndicatorSemanticFeature>();
  const maList: Array<{ period: number; ind: NormalizedIndSpec; series: Float64Array }> = [];

  for (const ind of specs) {
    if (ind.type === 'sma' || ind.type === 'ema') {
      const { feat, series } = extractSingleMaFeature(entry, ind);
      perIndicator.set(ind.id, feat);
      maList.push({ period: Math.round(Number(ind.params.period ?? 20)), ind, series });
    } else if (ind.type === 'rsi') {
      perIndicator.set(ind.id, extractRsiFeature(entry, ind));
    } else if (ind.type === 'volume') {
      perIndicator.set(ind.id, extractVolumeFeature(entry, ind));
    } else if (ind.type === 'macd') {
      perIndicator.set(ind.id, extractMacdFeature(entry, ind));
    } else if (ind.type === 'bb') {
      perIndicator.set(ind.id, extractBbFeature(entry, ind));
    }
  }

  const interMaPairs = new Map<string, IndicatorSemanticFeature>();
  if (maList.length >= 2) {
    maList.sort((a, b) => a.period - b.period || a.ind.type.localeCompare(b.ind.type));
    const atrArr = getOrComputeAtr(entry);
    const pairIndices: Array<[number, number]> = [];
    for (let i = 0; i < maList.length - 1; i += 1) pairIndices.push([i, i + 1]);
    if (maList.length >= 3) pairIndices.push([0, maList.length - 1]);
    for (const [i, j] of pairIndices) {
      const pf = extractInterMaFeature(
        maList[i].ind,
        maList[i].series,
        maList[j].ind,
        maList[j].series,
        atrArr,
      );
      interMaPairs.set(pf.id, pf);
    }
  }

  return { perIndicator, interMaPairs };
}

function getOrComputeIndicatorColumn(
  bundle: LoadedTimeframeBundle,
  ind: NormalizedIndSpec,
): IndicatorSemanticFeature[] {
  const cached = bundle.indicatorCache.get(ind.id) as IndicatorSemanticFeature[] | undefined;
  if (cached) return cached;

  const col: IndicatorSemanticFeature[] = [];
  for (const entry of bundle.entries) {
    if (ind.type === 'sma' || ind.type === 'ema') {
      col.push(extractSingleMaFeature(entry, ind).feat);
    } else if (ind.type === 'rsi') {
      col.push(extractRsiFeature(entry, ind));
    } else if (ind.type === 'volume') {
      col.push(extractVolumeFeature(entry, ind));
    } else if (ind.type === 'macd') {
      col.push(extractMacdFeature(entry, ind));
    } else {
      col.push(extractBbFeature(entry, ind));
    }
  }
  bundle.indicatorCache.set(ind.id, col);
  return col;
}

function getOrComputeInterMaColumn(
  bundle: LoadedTimeframeBundle,
  fastInd: NormalizedIndSpec,
  slowInd: NormalizedIndSpec,
): IndicatorSemanticFeature[] {
  const pid = `pair:${fastInd.id}:${slowInd.id}`;
  const cached = bundle.interMaCache.get(pid) as IndicatorSemanticFeature[] | undefined;
  if (cached) return cached;

  const fastPeriod = Math.max(2, Math.round(Number(fastInd.params.period ?? 20)));
  const slowPeriod = Math.max(2, Math.round(Number(slowInd.params.period ?? 50)));
  const col: IndicatorSemanticFeature[] = [];
  for (const entry of bundle.entries) {
    const fastMa =
      fastInd.type === 'sma'
        ? computeSmaFeature(entry.close, fastPeriod)
        : computeEmaFeature(entry.close, fastPeriod);
    const slowMa =
      slowInd.type === 'sma'
        ? computeSmaFeature(entry.close, slowPeriod)
        : computeEmaFeature(entry.close, slowPeriod);
    const atrArr = getOrComputeAtr(entry);
    col.push(extractInterMaFeature(fastInd, fastMa, slowInd, slowMa, atrArr));
  }
  bundle.interMaCache.set(pid, col);
  return col;
}

// ---------------------------------------------------------------------------
// Weighting, Similarity Scoring & Match Explanations
// ---------------------------------------------------------------------------

function computeWeights(specs: NormalizedIndSpec[]): {
  candleW: number;
  indW: number;
  breakdown: Map<string, number>;
} {
  const nInd = specs.length;
  const breakdown = new Map<string, number>();
  if (nInd === 0) {
    breakdown.set('candlesticks', 1.0);
    return { candleW: 1.0, indW: 0.0, breakdown };
  }
  const candleW = nInd === 1 ? 0.65 : nInd === 2 ? 0.62 : 0.6;
  const indW = roundDec(1.0 - candleW, 6);
  breakdown.set('candlesticks', candleW);

  const perShare = indW / nInd;
  const maInds = specs.filter((i) => i.type === 'sma' || i.type === 'ema');
  const otherInds = specs.filter((i) => i.type !== 'sma' && i.type !== 'ema');

  for (const ind of otherInds) breakdown.set(ind.id, perShare);

  if (maInds.length === 1) {
    breakdown.set(maInds[0].id, perShare);
  } else if (maInds.length >= 2) {
    const maTotal = perShare * maInds.length;
    const singlePool = maTotal * 0.68;
    const pairPool = maTotal * 0.32;
    for (const ind of maInds) breakdown.set(ind.id, singlePool / maInds.length);
    const sortedMa = [...maInds].sort(
      (a, b) =>
        Math.round(Number(a.params.period ?? 20)) - Math.round(Number(b.params.period ?? 20)) ||
        a.type.localeCompare(b.type),
    );
    const pairIndices: Array<[number, number]> = [];
    for (let i = 0; i < sortedMa.length - 1; i += 1) pairIndices.push([i, i + 1]);
    if (sortedMa.length >= 3) pairIndices.push([0, sortedMa.length - 1]);
    for (const [i, j] of pairIndices) {
      breakdown.set(`pair:${sortedMa[i].id}:${sortedMa[j].id}`, pairPool / pairIndices.length);
    }
  }

  return { candleW, indW, breakdown };
}

function pairIndicatorSimilarity(
  qFeat: IndicatorSemanticFeature,
  cFeat: IndicatorSemanticFeature,
): number {
  if (!qFeat.valid) return 0.5;
  if (!cFeat.valid) return 0.25;

  const qt = qFeat.tags;
  const ct = cFeat.tags;

  if (qFeat.type === 'rsi') {
    const qRsi = qt.rsi;
    const cRsi = ct.rsi;
    const simAbs = Math.exp(-(((qRsi - cRsi) / 11.0) ** 2));
    let simRegime = simAbs;
    if (qRsi >= 78.0) {
      simRegime = 1.0 / (1.0 + Math.exp(-(cRsi - 76.0) / 2.6));
    } else if (qRsi <= 32.0) {
      simRegime = 1.0 / (1.0 + Math.exp(-(34.0 - cRsi) / 2.6));
    }
    const simSlope = Math.exp(-(((qt.rsi_slope - ct.rsi_slope) / 0.85) ** 2));
    return clamp(0.55 * simAbs + 0.3 * simRegime + 0.15 * simSlope, 0.0, 1.0);
  }

  let sqDist = 0;
  for (let i = 0; i < qFeat.vector.length; i += 1) {
    const d = qFeat.vector[i] - cFeat.vector[i];
    sqDist += d * d;
  }
  const cos = cosine01(qFeat.vector, cFeat.vector);

  if (qFeat.type === 'sma' || qFeat.type === 'ema') {
    const rbf = Math.exp(-sqDist / 6.8);
    const baseSim = 0.42 * cos + 0.58 * rbf;
    const eventSims: number[] = [];
    if (qt.cross_up >= 0.5) {
      eventSims.push(Math.exp(-(((qt.cross_up - ct.cross_up) / 0.38) ** 2)));
    }
    if (qt.cross_down >= 0.5) {
      eventSims.push(Math.exp(-(((qt.cross_down - ct.cross_down) / 0.38) ** 2)));
    }
    if (qt.support >= 0.48) {
      eventSims.push(Math.exp(-(((qt.support - ct.support) / 0.38) ** 2)));
    }
    if (qt.resistance >= 0.48) {
      eventSims.push(Math.exp(-(((qt.resistance - ct.resistance) / 0.38) ** 2)));
    }
    if (eventSims.length > 0) {
      const meanEv = eventSims.reduce((a, b) => a + b, 0) / eventSims.length;
      return clamp(0.58 * baseSim + 0.42 * meanEv, 0.0, 1.0);
    }
    return clamp(baseSim, 0.0, 1.0);
  }

  if (qFeat.type === 'inter_ma') {
    const rbf = Math.exp(-sqDist / 4.8);
    const alignSim = Math.exp(-(((qt.alignment - ct.alignment) / 0.85) ** 2));
    return clamp(0.3 * cos + 0.4 * rbf + 0.3 * alignSim, 0.0, 1.0);
  }

  if (qFeat.type === 'volume') {
    const rbf = Math.exp(-sqDist / 5.2);
    const surgeSim = Math.exp(-(((qt.surge - ct.surge) / 0.4) ** 2));
    const drySim = Math.exp(-(((qt.dryup - ct.dryup) / 0.4) ** 2));
    return clamp(0.28 * cos + 0.42 * rbf + 0.2 * surgeSim + 0.1 * drySim, 0.0, 1.0);
  }

  const rbf = Math.exp(-sqDist / 5.8);
  return clamp(0.38 * cos + 0.62 * rbf, 0.0, 1.0);
}

function calibrateScore(rawSim: number): number {
  const x = clamp(rawSim, 0.0, 1.0);
  return roundDec(clamp(Math.pow(x, 0.95) * 100.0, 0.0, 99.9), 1);
}

function priceProximity(priceA: number, priceB: number): number {
  if (priceA <= 0 || priceB <= 0) return 0.0;
  const logDiff = Math.abs(Math.log(priceA / priceB));
  return Math.exp(-((logDiff / 0.42) ** 2));
}

function explainSimilarityMatch(
  qEntry: LoadedSymbolData,
  cEntry: LoadedSymbolData,
  qInd: IndicatorFeatureBundle | null,
  cInd: IndicatorFeatureBundle | null,
  specs: NormalizedIndSpec[],
  candleScore: number,
  indicatorScore: number | null,
  isFallback: boolean,
  fallbackReason: string | null,
): string[] {
  const reasons: string[] = [];

  if (isFallback) {
    if (fallbackReason) reasons.push(fallbackReason);
    else if (cEntry.sector) reasons.push(`Same sector: ${cEntry.sector}`);
    if (candleScore >= 42.0) reasons.push('Partial candle resemblance');
    return reasons.slice(0, 4);
  }

  const qt = qEntry.candleTags;
  const ct = cEntry.candleTags;

  if (candleScore >= 70.0) reasons.push('Similar candle structure');
  else if (candleScore >= 54.0) reasons.push('Matching price trajectory');

  if ((qt.breakout ?? 0) >= 0.6 && (ct.breakout ?? 0) >= 0.55) {
    reasons.push('Breakout setup');
  } else if ((qt.breakdown ?? 0) >= 0.6 && (ct.breakdown ?? 0) >= 0.55) {
    reasons.push('Breakdown structure');
  } else if ((qt.tight_now ?? 0) >= 0.62 && (ct.tight_now ?? 0) >= 0.58) {
    reasons.push('Tight consolidation base');
  } else if ((qt.pullback ?? 0) >= 0.52 && (ct.pullback ?? 0) >= 0.48) {
    reasons.push('Pullback in uptrend');
  } else if ((qt.oversold_reversal ?? 0) >= 0.55 && (ct.oversold_reversal ?? 0) >= 0.5) {
    reasons.push('Oversold bounce');
  } else if ((qt.near_52w_high ?? 0) >= 0.78 && (ct.near_52w_high ?? 0) >= 0.72) {
    reasons.push('Near 52W high');
  }

  if (specs.length > 0 && qInd && cInd) {
    for (const [pairId, qPair] of qInd.interMaPairs.entries()) {
      const cPair = cInd.interMaPairs.get(pairId);
      if (!cPair) continue;
      const parts = qPair.label.split('/');
      const fastLbl = parts.length === 2 ? parts[0] : 'Fast MA';
      const slowLbl = parts.length === 2 ? parts[1] : 'Slow MA';
      if (qPair.tags.golden_cross >= 0.55 && cPair.tags.golden_cross >= 0.5) {
        reasons.push(`${fastLbl}/${slowLbl} bullish cross`);
      } else if (qPair.tags.death_cross >= 0.55 && cPair.tags.death_cross >= 0.5) {
        reasons.push(`${fastLbl}/${slowLbl} bearish cross`);
      } else if (qPair.tags.alignment >= 0.28 && cPair.tags.alignment >= 0.28) {
        reasons.push(`${fastLbl} > ${slowLbl}`);
      } else if (qPair.tags.alignment <= -0.28 && cPair.tags.alignment <= -0.28) {
        reasons.push(`${fastLbl} < ${slowLbl}`);
      }
    }

    for (const ind of specs) {
      const qFeat = qInd.perIndicator.get(ind.id);
      const cFeat = cInd.perIndicator.get(ind.id);
      if (!qFeat || !cFeat || !qFeat.valid || !cFeat.valid) continue;
      const qTags = qFeat.tags;
      const cTags = cFeat.tags;

      if (ind.type === 'sma' || ind.type === 'ema') {
        const lbl = ind.label;
        if (qTags.cross_up >= 0.5 && cTags.cross_up >= 0.45) {
          reasons.push(`Breaking above ${lbl}`);
        } else if (qTags.cross_down >= 0.5 && cTags.cross_down >= 0.45) {
          reasons.push(`Breaking below ${lbl}`);
        } else if (qTags.support >= 0.48 && cTags.support >= 0.42) {
          reasons.push(`Support near ${lbl}`);
        } else if (qTags.resistance >= 0.48 && cTags.resistance >= 0.42) {
          reasons.push(`Resistance near ${lbl}`);
        } else if (qTags.above_regime >= 0.55 && cTags.above_regime >= 0.55) {
          reasons.push(`Holding above ${lbl}`);
        } else if (qTags.above_regime <= -0.55 && cTags.above_regime <= -0.55) {
          reasons.push(`Trading below ${lbl}`);
        }
      } else if (ind.type === 'rsi') {
        const qRsi = qTags.rsi;
        const cRsi = cTags.rsi;
        if (qRsi >= 80.0 && cRsi >= 80.0) reasons.push('RSI > 80');
        else if (qRsi >= 70.0 && cRsi >= 70.0) reasons.push('RSI overbought (70+)');
        else if (qRsi <= 30.0 && cRsi <= 30.0) reasons.push('RSI < 30');
        else if (qRsi <= 40.0 && cRsi <= 40.0) reasons.push('RSI oversold zone');
        else if (Math.abs(qRsi - cRsi) <= 9.0) reasons.push(`Similar RSI (~${Math.round(cRsi)})`);
      } else if (ind.type === 'volume') {
        if (qTags.surge >= 0.52 && cTags.surge >= 0.48) reasons.push('Recent volume surge');
        else if (qTags.dryup >= 0.52 && cTags.dryup >= 0.48) reasons.push('Volume contraction');
        else if (qTags.up_balance >= 0.35 && cTags.up_balance >= 0.35) {
          reasons.push('Strong buying volume');
        }
      } else if (ind.type === 'macd') {
        if (qTags.bull_cross >= 0.48 && cTags.bull_cross >= 0.45) {
          reasons.push('MACD bullish crossover');
        } else if (qTags.bear_cross >= 0.48 && cTags.bear_cross >= 0.45) {
          reasons.push('MACD bearish crossover');
        } else if (
          qTags.hist_norm >= 0.35 &&
          cTags.hist_norm >= 0.35 &&
          qTags.hist_slope > 0 &&
          cTags.hist_slope > 0
        ) {
          reasons.push('MACD momentum expanding');
        } else if (qTags.above_zero >= 0.45 && cTags.above_zero >= 0.45) {
          reasons.push('MACD above zero');
        } else if (qTags.above_zero <= -0.45 && cTags.above_zero <= -0.45) {
          reasons.push('MACD below zero');
        }
      } else if (ind.type === 'bb') {
        if (qTags.squeeze >= 0.52 && cTags.squeeze >= 0.48) reasons.push('Bollinger squeeze');
        else if (qTags.upper_break >= 0.52 && cTags.upper_break >= 0.48) {
          reasons.push('Upper band breakout');
        } else if (qTags.lower_break >= 0.52 && cTags.lower_break >= 0.48) {
          reasons.push('Lower band test');
        } else if (Math.abs(qTags.pct_b - cTags.pct_b) <= 0.2) {
          reasons.push('Similar Bollinger position');
        }
      }
    }
  }

  if (reasons.length === 0) {
    if (indicatorScore !== null && indicatorScore >= 65.0) {
      reasons.push('Aligned indicator regime');
    } else {
      reasons.push('Related chart structure');
    }
  }

  return Array.from(new Set(reasons)).slice(0, 5);
}

// ---------------------------------------------------------------------------
// Public Static Similarity Scanner
// ---------------------------------------------------------------------------

export function runStaticSimilar(
  bundle: LoadedTimeframeBundle,
  querySymbol: string,
  req: SimilarRequest,
): SimilarResponse {
  const t0 = performance.now();
  const limit = req.limit ?? 12;
  const qIdx = bundle.symbolToIdx.get(querySymbol);
  if (qIdx === undefined) {
    throw new Error(`Symbol '${querySymbol}' not found on timeframe '${bundle.timeframe}'`);
  }
  const qEntry = bundle.entries[qIdx];
  const specs = normalizeSpecs(req.active_indicators);
  const { candleW: initCandleW, indW: initIndW, breakdown } = computeWeights(specs);
  let candleW = initCandleW;
  let indW = initIndW;

  const n = bundle.entries.length;
  const candleSims = new Float64Array(n);

  // 1. Vectorized scale-invariant candlestick similarity across all N symbols
  for (let i = 0; i < n; i += 1) {
    const cEntry = bundle.entries[i];
    const cosTraj = clamp(dot(cEntry.trajUnit, qEntry.trajUnit), -1.0, 1.0);
    const cosMorph = clamp(dot(cEntry.morphUnit, qEntry.morphUnit), -1.0, 1.0);
    const cosReg = clamp(dot(cEntry.regimeUnit, qEntry.regimeUnit), -1.0, 1.0);

    const simTraj = Math.pow(0.5 * (cosTraj + 1.0), 1.35);
    const simMorph = Math.pow(0.5 * (cosMorph + 1.0), 1.25);

    let regSq = 0;
    for (let j = 0; j < qEntry.regimeRaw.length; j += 1) {
      const d = cEntry.regimeRaw[j] - qEntry.regimeRaw[j];
      regSq += d * d;
    }
    const simRegRbf = Math.exp(-regSq / 9.5);
    const simReg = 0.45 * Math.pow(0.5 * (cosReg + 1.0), 1.25) + 0.55 * simRegRbf;
    candleSims[i] = clamp(0.5 * simTraj + 0.25 * simMorph + 0.25 * simReg, 0.0, 1.0);
  }

  // 2. Active semantic indicator similarities
  let qIndBundle: IndicatorFeatureBundle | null = null;
  let indSims: Float64Array | null = null;
  const candIndCols = new Map<string, IndicatorSemanticFeature[]>();
  const candPairCols = new Map<string, IndicatorSemanticFeature[]>();
  const rawTotals = new Float64Array(n);

  if (specs.length > 0 && n > 0) {
    qIndBundle = extractIndicatorFeatureBundle(qEntry, specs);
    for (const ind of specs) {
      candIndCols.set(ind.id, getOrComputeIndicatorColumn(bundle, ind));
    }

    const maInds = specs
      .filter((i) => i.type === 'sma' || i.type === 'ema')
      .sort(
        (a, b) =>
          Math.round(Number(a.params.period ?? 20)) - Math.round(Number(b.params.period ?? 20)) ||
          a.type.localeCompare(b.type),
      );
    if (maInds.length >= 2) {
      const pairIndices: Array<[number, number]> = [];
      for (let i = 0; i < maInds.length - 1; i += 1) pairIndices.push([i, i + 1]);
      if (maInds.length >= 3) pairIndices.push([0, maInds.length - 1]);
      for (const [i, j] of pairIndices) {
        const pid = `pair:${maInds[i].id}:${maInds[j].id}`;
        candPairCols.set(pid, getOrComputeInterMaColumn(bundle, maInds[i], maInds[j]));
      }
    }

    const activeWeights: Array<{ kind: 'single' | 'pair'; fid: string; w: number }> = [];
    for (const ind of specs) {
      const qf = qIndBundle.perIndicator.get(ind.id);
      if (qf && qf.valid) {
        activeWeights.push({ kind: 'single', fid: ind.id, w: breakdown.get(ind.id) ?? 0 });
      }
    }
    for (const [pid, qpf] of qIndBundle.interMaPairs.entries()) {
      if (qpf.valid) {
        activeWeights.push({ kind: 'pair', fid: pid, w: breakdown.get(pid) ?? 0 });
      }
    }

    const totalValidW = activeWeights.reduce((acc, item) => acc + item.w, 0);
    if (totalValidW > EPS) {
      indSims = new Float64Array(n);
      for (const item of activeWeights) {
        const relW = item.w / totalValidW;
        const qFeat =
          item.kind === 'single'
            ? qIndBundle.perIndicator.get(item.fid)!
            : qIndBundle.interMaPairs.get(item.fid)!;
        const col =
          item.kind === 'single' ? candIndCols.get(item.fid)! : candPairCols.get(item.fid)!;
        for (let i = 0; i < n; i += 1) {
          indSims[i] += relW * pairIndicatorSimilarity(qFeat, col[i]);
        }
      }
      for (let i = 0; i < n; i += 1) {
        rawTotals[i] = candleW * candleSims[i] + indW * indSims[i];
      }
    } else {
      candleW = 1.0;
      indW = 0.0;
      rawTotals.set(candleSims);
    }
  } else {
    rawTotals.set(candleSims);
  }

  // 3. Rank excluding query symbol itself
  type ScoredTuple = { idx: number; tot: number; candle: number; ind: number | null };
  const scored: ScoredTuple[] = [];
  for (let i = 0; i < n; i += 1) {
    if (bundle.symbols[i] === querySymbol) continue;
    scored.push({
      idx: i,
      tot: calibrateScore(rawTotals[i]),
      candle: calibrateScore(candleSims[i]),
      ind: indSims ? calibrateScore(indSims[i]) : null,
    });
  }
  scored.sort((a, b) => b.tot - a.tot);

  type SelectedTuple = ScoredTuple & { isFallback: boolean; fallbackReason: string | null };
  const selected: SelectedTuple[] = [];
  for (const item of scored) {
    if (item.tot >= DEFAULT_SOFT_FLOOR && selected.length < limit) {
      selected.push({ ...item, isFallback: false, fallbackReason: null });
    }
  }

  // 4. Worst-case fallback logic (Index -> benchmark indices; Stock -> industry/sector -> price range)
  if (selected.length < limit && scored.length > selected.length) {
    const chosenIds = new Set(selected.map((s) => s.idx));
    const remaining = scored.filter((s) => !chosenIds.has(s.idx));

    if (qEntry.assetType === 'index') {
      const benchOrder = new Map<string, number>(
        BENCHMARK_FALLBACK_INDICES.map((sym, rank) => [sym, rank]),
      );
      const benchPool = remaining
        .filter((r) => benchOrder.has(bundle.symbols[r.idx]))
        .sort((a, b) => (benchOrder.get(bundle.symbols[a.idx]) ?? 99) - (benchOrder.get(bundle.symbols[b.idx]) ?? 99));
      const otherIndices = remaining.filter(
        (r) => bundle.entries[r.idx].assetType === 'index' && !benchOrder.has(bundle.symbols[r.idx]),
      );
      const otherStocks = remaining.filter((r) => bundle.entries[r.idx].assetType !== 'index');

      for (const item of benchPool) {
        if (selected.length >= limit) break;
        selected.push({ ...item, isFallback: true, fallbackReason: 'Benchmark index fallback' });
      }
      for (const item of otherIndices) {
        if (selected.length >= limit) break;
        selected.push({ ...item, isFallback: true, fallbackReason: 'Benchmark index fallback' });
      }
      for (const item of otherStocks) {
        if (selected.length >= limit) break;
        selected.push({ ...item, isFallback: true, fallbackReason: 'Closest available setup' });
      }
    } else {
      const qSector = qEntry.sector.trim().toLowerCase();
      const qIndustry = (qEntry.industry || qEntry.sector).trim().toLowerCase();

      const sameIndustry: Array<ScoredTuple & { rankKey: number }> = [];
      const sameSector: Array<ScoredTuple & { rankKey: number }> = [];
      const similarPrice: Array<ScoredTuple & { rankKey: number }> = [];
      const otherPool: Array<ScoredTuple & { rankKey: number }> = [];

      for (const item of remaining) {
        const cEntry = bundle.entries[item.idx];
        if (cEntry.assetType === 'index') {
          otherPool.push({ ...item, rankKey: item.tot });
          continue;
        }
        const cSec = cEntry.sector.trim().toLowerCase();
        const cIndName = (cEntry.industry || cEntry.sector).trim().toLowerCase();
        const pProx = priceProximity(qEntry.lastClose, cEntry.lastClose);

        if (qIndustry && qIndustry !== 'unknown' && cIndName === qIndustry) {
          sameIndustry.push({ ...item, rankKey: item.tot + 15.0 * pProx });
        } else if (qSector && qSector !== 'unknown' && cSec === qSector) {
          sameSector.push({ ...item, rankKey: item.tot + 12.0 * pProx });
        } else if (pProx >= 0.4) {
          similarPrice.push({ ...item, rankKey: pProx * 60.0 + item.tot * 0.4 });
        } else {
          otherPool.push({ ...item, rankKey: item.tot });
        }
      }

      sameIndustry.sort((a, b) => b.rankKey - a.rankKey);
      sameSector.sort((a, b) => b.rankKey - a.rankKey);
      similarPrice.sort((a, b) => b.rankKey - a.rankKey);
      otherPool.sort((a, b) => b.rankKey - a.rankKey);

      for (const item of sameIndustry) {
        if (selected.length >= limit) break;
        const lbl = bundle.entries[item.idx].industry || bundle.entries[item.idx].sector;
        selected.push({ ...item, isFallback: true, fallbackReason: `Similar industry: ${lbl}` });
      }
      for (const item of sameSector) {
        if (selected.length >= limit) break;
        const lbl = bundle.entries[item.idx].sector;
        selected.push({ ...item, isFallback: true, fallbackReason: `Similar sector: ${lbl}` });
      }
      for (const item of similarPrice) {
        if (selected.length >= limit) break;
        selected.push({ ...item, isFallback: true, fallbackReason: 'Similar price range' });
      }
      for (const item of otherPool) {
        if (selected.length >= limit) break;
        selected.push({ ...item, isFallback: true, fallbackReason: 'Closest available setup' });
      }
    }
  }

  // 5. Materialize response with mini-candles, mini-indicators, and feedback lookup
  const activeConfigs = specs.map((s) => s.config);
  const matches: SimilarMatch[] = selected.map((item) => {
    const cEntry = bundle.entries[item.idx];
    let cIndBundle: IndicatorFeatureBundle | null = null;
    if (specs.length > 0 && qIndBundle) {
      const perIndicator = new Map<string, IndicatorSemanticFeature>();
      const interMaPairs = new Map<string, IndicatorSemanticFeature>();
      for (const ind of specs) {
        perIndicator.set(ind.id, candIndCols.get(ind.id)![item.idx]);
      }
      for (const [pid, col] of candPairCols.entries()) {
        interMaPairs.set(pid, col[item.idx]);
      }
      cIndBundle = { perIndicator, interMaPairs };
    }

    const reasons = explainSimilarityMatch(
      qEntry,
      cEntry,
      qIndBundle,
      cIndBundle,
      specs,
      item.candle,
      item.ind,
      item.isFallback,
      item.fallbackReason,
    );

    return {
      symbol: cEntry.symbol,
      name: cEntry.name,
      sector: cEntry.sector,
      asset_type: cEntry.assetType,
      timeframe: bundle.timeframe,
      window_end: cEntry.windowEnd,
      similarity_score: item.tot,
      candle_score: item.candle,
      indicator_score: item.ind,
      is_fallback: item.isFallback,
      fallback_reason: item.fallbackReason,
      reasons,
      last_close: roundDec(cEntry.lastClose, 4),
      change_pct: roundDec(cEntry.changePct, 3),
      near_52w_high_pct: roundDec(cEntry.near52wHighPct, 3),
      mini_candles: extractCandleBars(cEntry, 45),
      mini_indicators: buildMiniIndicators(cEntry, activeConfigs, 45),
      current_feedback: isCloudSessionActive()
        ? lookupCloudFeedback(cEntry.symbol, bundle.timeframe, cEntry.windowEnd)
        : lookupCurrentFeedback(cEntry.symbol, bundle.timeframe, cEntry.windowEnd),
    };
  });

  return {
    query_symbol: qEntry.symbol,
    query_timeframe: bundle.timeframe,
    query_window_end: qEntry.windowEnd,
    candle_weight: roundDec(candleW, 4),
    indicator_weight: roundDec(indW, 4),
    active_indicator_labels: specs.map((s) => s.label),
    matches,
    compute_ms: roundDec(performance.now() - t0, 2),
  };
}
