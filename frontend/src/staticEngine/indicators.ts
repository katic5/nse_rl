import type {
  ChartStats,
  IndicatorConfig,
  IndicatorPane,
  IndicatorPoint,
  IndicatorSeries,
  MiniIndicatorSeries,
  Timeframe,
  VolumePoint,
} from '../types/api';
import {
  getCanonicalIndicatorId,
  getIndicatorColor,
  getIndicatorLabel,
  normalizeIndicator,
} from '../lib/indicators';
import { EPS, type LoadedSymbolData, type StaticUniverseMeta } from './loader';

export function roundDec(val: number, decimals: number): number {
  const factor = 10 ** decimals;
  return Math.round(val * factor) / factor;
}

export function cleanOptional(val: number | null | undefined, decimals: number): number | null {
  if (val === null || val === undefined || !Number.isFinite(val)) return null;
  return roundDec(val, decimals);
}

// ---------------------------------------------------------------------------
// Feature-engine smooth arrays (matches backend/engine/features.py)
// ---------------------------------------------------------------------------

export function computeSmaFeature(values: Float64Array, period: number): Float64Array {
  const n = values.length;
  const p = Math.max(1, Math.min(Math.round(period), n));
  const out = new Float64Array(n);
  let sum = 0;
  for (let i = 0; i < n; i += 1) {
    sum += values[i];
    if (i >= p) {
      sum -= values[i - p];
      out[i] = sum / p;
    } else {
      out[i] = sum / (i + 1);
    }
  }
  return out;
}

export function computeEmaFeature(values: Float64Array, period: number): Float64Array {
  const n = values.length;
  const p = Math.max(1, Math.round(period));
  const alpha = 2.0 / (p + 1.0);
  const oneMinus = 1.0 - alpha;
  const out = new Float64Array(n);
  if (n === 0) return out;
  out[0] = values[0];
  for (let i = 1; i < n; i += 1) {
    out[i] = alpha * values[i] + oneMinus * out[i - 1];
  }
  return out;
}

export function computeRmaFeature(values: Float64Array, period: number): Float64Array {
  const n = values.length;
  const p = Math.max(1, Math.round(period));
  const alpha = 1.0 / p;
  const oneMinus = 1.0 - alpha;
  const out = new Float64Array(n);
  if (n === 0) return out;
  out[0] = values[0];
  for (let i = 1; i < n; i += 1) {
    out[i] = alpha * values[i] + oneMinus * out[i - 1];
  }
  return out;
}

export function computeAtrFeature(
  high: Float64Array,
  low: Float64Array,
  close: Float64Array,
  period = 14,
): Float64Array {
  const n = close.length;
  const tr = new Float64Array(n);
  if (n === 0) return tr;
  tr[0] = Math.max(high[0] - low[0], EPS);
  for (let i = 1; i < n; i += 1) {
    const prevC = close[i - 1];
    tr[i] = Math.max(
      high[i] - low[i],
      Math.abs(high[i] - prevC),
      Math.abs(low[i] - prevC),
    );
  }
  const atr = computeRmaFeature(tr, period);
  for (let i = 0; i < n; i += 1) {
    const floor = Math.max(Math.abs(close[i]) * 1e-4, 1e-6);
    if (atr[i] < floor) atr[i] = floor;
  }
  return atr;
}

export function getOrComputeAtr(entry: LoadedSymbolData): Float64Array {
  if (!entry.atrSeries) {
    entry.atrSeries = computeAtrFeature(entry.high, entry.low, entry.close, 14);
  }
  return entry.atrSeries;
}

export function computeRsiFeature(close: Float64Array, period = 14): Float64Array {
  const n = close.length;
  const out = new Float64Array(n);
  if (n < 2) {
    out.fill(50.0);
    return out;
  }
  const gains = new Float64Array(n);
  const losses = new Float64Array(n);
  for (let i = 1; i < n; i += 1) {
    const d = close[i] - close[i - 1];
    if (d > 0) gains[i] = d;
    else if (d < 0) losses[i] = -d;
  }
  const avgGain = computeRmaFeature(gains, period);
  const avgLoss = computeRmaFeature(losses, period);

  for (let i = 0; i < n; i += 1) {
    const g = avgGain[i];
    const l = avgLoss[i];
    if (g <= EPS && l <= EPS) {
      out[i] = 50.0;
    } else if (l <= EPS) {
      out[i] = 100.0;
    } else {
      const rs = g / l;
      const r = 100.0 - 100.0 / (1.0 + rs);
      out[i] = Math.max(0.0, Math.min(100.0, r));
    }
  }
  return out;
}

export function computeMacdFeature(
  close: Float64Array,
  fast = 12,
  slow = 26,
  signal = 9,
): { macd: Float64Array; signal: Float64Array; histogram: Float64Array } {
  const emaFast = computeEmaFeature(close, fast);
  const emaSlow = computeEmaFeature(close, slow);
  const n = close.length;
  const macdLine = new Float64Array(n);
  for (let i = 0; i < n; i += 1) {
    macdLine[i] = emaFast[i] - emaSlow[i];
  }
  const signalLine = computeEmaFeature(macdLine, signal);
  const histogram = new Float64Array(n);
  for (let i = 0; i < n; i += 1) {
    histogram[i] = macdLine[i] - signalLine[i];
  }
  return { macd: macdLine, signal: signalLine, histogram };
}

export function computeBollingerFeature(
  close: Float64Array,
  period = 20,
  numStd = 2.0,
): {
  upper: Float64Array;
  middle: Float64Array;
  lower: Float64Array;
  pctB: Float64Array;
  bandwidth: Float64Array;
} {
  const n = close.length;
  const p = Math.max(2, Math.min(Math.round(period), n));
  const middle = computeSmaFeature(close, p);
  const upper = new Float64Array(n);
  const lower = new Float64Array(n);
  const pctB = new Float64Array(n);
  const bandwidth = new Float64Array(n);

  for (let i = 0; i < n; i += 1) {
    const start = Math.max(0, i - p + 1);
    const len = i - start + 1;
    const mean = middle[i];
    let varSum = 0;
    for (let j = start; j <= i; j += 1) {
      const d = close[j] - mean;
      varSum += d * d;
    }
    const std = Math.sqrt(varSum / len);
    upper[i] = mean + numStd * std;
    lower[i] = mean - numStd * std;
    const width = Math.max(upper[i] - lower[i], Math.abs(mean) * 1e-4 + EPS);
    pctB[i] = (close[i] - lower[i]) / width;
    bandwidth[i] = width / Math.max(Math.abs(mean), EPS);
  }
  return { upper, middle, lower, pctB, bandwidth };
}

// ---------------------------------------------------------------------------
// Chart display indicators (matches backend/data/indicators.py + routes_charts.py)
// ---------------------------------------------------------------------------

function calcSmaDisplay(close: Float64Array, period: number): Array<number | null> {
  const n = close.length;
  const p = Math.max(1, Math.round(period));
  const out: Array<number | null> = new Array(n).fill(null);
  let sum = 0;
  for (let i = 0; i < n; i += 1) {
    sum += close[i];
    if (i >= p) sum -= close[i - p];
    if (i >= p - 1) out[i] = sum / p;
  }
  return out;
}

function calcEmaDisplay(close: Float64Array, period: number): Array<number | null> {
  const n = close.length;
  const p = Math.max(1, Math.round(period));
  const alpha = 2.0 / (p + 1.0);
  const oneMinus = 1.0 - alpha;
  const out: Array<number | null> = new Array(n).fill(null);
  if (n === 0) return out;
  let emaVal = close[0];
  if (p === 1) out[0] = emaVal;
  for (let i = 1; i < n; i += 1) {
    emaVal = alpha * close[i] + oneMinus * emaVal;
    if (i >= p - 1) out[i] = emaVal;
  }
  return out;
}

function calcVolumeDisplay(
  volume: Float64Array,
  maPeriod = 20,
): {
  volume: Array<number | null>;
  volumeMa: Array<number | null>;
  relVolume: Array<number | null>;
} {
  const n = volume.length;
  const p = Math.max(1, Math.round(maPeriod));
  const volOut: Array<number | null> = new Array(n);
  const maOut: Array<number | null> = new Array(n);
  const relOut: Array<number | null> = new Array(n);
  let sum = 0;
  for (let i = 0; i < n; i += 1) {
    const v = Number.isFinite(volume[i]) ? volume[i] : 0;
    volOut[i] = v;
    sum += v;
    if (i >= p) sum -= Number.isFinite(volume[i - p]) ? volume[i - p] : 0;
    const denom = Math.min(i + 1, p);
    const ma = sum / denom;
    maOut[i] = ma;
    relOut[i] = ma > 0 ? v / ma : null;
  }
  return { volume: volOut, volumeMa: maOut, relVolume: relOut };
}

function calcRsiDisplay(close: Float64Array, period = 14): Array<number | null> {
  const n = close.length;
  const p = Math.max(1, Math.round(period));
  const out: Array<number | null> = new Array(n).fill(null);
  if (n <= p) return out;

  const alpha = 1.0 / p;
  const oneMinus = 1.0 - alpha;
  let avgGain = Math.max(0, close[1] - close[0]);
  let avgLoss = Math.max(0, close[0] - close[1]);

  if (p === 1) {
    out[1] = avgLoss === 0 ? (avgGain === 0 ? 50 : 100) : 100 - 100 / (1 + avgGain / avgLoss);
  }

  for (let i = 2; i < n; i += 1) {
    const delta = close[i] - close[i - 1];
    const g = delta > 0 ? delta : 0;
    const l = delta < 0 ? -delta : 0;
    avgGain = alpha * g + oneMinus * avgGain;
    avgLoss = alpha * l + oneMinus * avgLoss;
    if (i >= p) {
      if (avgLoss === 0 && avgGain === 0) out[i] = 50.0;
      else if (avgLoss === 0) out[i] = 100.0;
      else out[i] = 100.0 - 100.0 / (1.0 + avgGain / avgLoss);
    }
  }
  return out;
}

function calcMacdDisplay(
  close: Float64Array,
  fast = 12,
  slow = 26,
  signal = 9,
): {
  macd: Array<number | null>;
  signal: Array<number | null>;
  histogram: Array<number | null>;
} {
  const n = close.length;
  const emaFast = calcEmaDisplay(close, fast);
  const emaSlow = calcEmaDisplay(close, slow);
  const macdLine: Array<number | null> = new Array(n).fill(null);
  const signalLine: Array<number | null> = new Array(n).fill(null);
  const histogram: Array<number | null> = new Array(n).fill(null);

  const sigP = Math.max(1, Math.round(signal));
  const alpha = 2.0 / (sigP + 1.0);
  const oneMinus = 1.0 - alpha;
  let sigCount = 0;
  let sigVal = 0;

  for (let i = 0; i < n; i += 1) {
    const f = emaFast[i];
    const s = emaSlow[i];
    if (f !== null && s !== null) {
      const m = f - s;
      macdLine[i] = m;
      if (sigCount === 0) {
        sigVal = m;
      } else {
        sigVal = alpha * m + oneMinus * sigVal;
      }
      sigCount += 1;
      if (sigCount >= sigP) {
        signalLine[i] = sigVal;
        histogram[i] = m - sigVal;
      }
    }
  }
  return { macd: macdLine, signal: signalLine, histogram };
}

function calcBollingerDisplay(
  close: Float64Array,
  period = 20,
  stdDev = 2.0,
): {
  upper: Array<number | null>;
  middle: Array<number | null>;
  lower: Array<number | null>;
  pctB: Array<number | null>;
} {
  const n = close.length;
  const p = Math.max(1, Math.round(period));
  const upper: Array<number | null> = new Array(n).fill(null);
  const middle: Array<number | null> = new Array(n).fill(null);
  const lower: Array<number | null> = new Array(n).fill(null);
  const pctB: Array<number | null> = new Array(n).fill(null);

  for (let i = p - 1; i < n; i += 1) {
    let sum = 0;
    for (let j = i - p + 1; j <= i; j += 1) sum += close[j];
    const mid = sum / p;
    let varSum = 0;
    for (let j = i - p + 1; j <= i; j += 1) {
      const d = close[j] - mid;
      varSum += d * d;
    }
    const sd = Math.sqrt(varSum / p);
    const up = mid + stdDev * sd;
    const lo = mid - stdDev * sd;
    const span = up - lo;
    middle[i] = mid;
    upper[i] = up;
    lower[i] = lo;
    pctB[i] = span > 0 ? (close[i] - lo) / span : null;
  }
  return { upper, middle, lower, pctB };
}

function indicatorPane(type: IndicatorConfig['type']): IndicatorPane {
  if (type === 'volume') return 'volume';
  if (type === 'rsi') return 'rsi';
  if (type === 'macd') return 'macd';
  return 'main';
}

function lastNonNull(values: Array<number | null>): number | null {
  for (let i = values.length - 1; i >= 0; i -= 1) {
    if (values[i] !== null) return values[i];
  }
  return null;
}

export function buildChartIndicators(
  entry: LoadedSymbolData,
  activeIndicators: IndicatorConfig[],
  tailBars?: number,
): IndicatorSeries[] {
  if (entry.count === 0 || activeIndicators.length === 0) return [];
  const visible = activeIndicators
    .filter((ind) => ind.visible !== false)
    .map((ind, idx) => normalizeIndicator(ind, idx));
  if (visible.length === 0) return [];

  const total = entry.count;
  const start = tailBars && tailBars > 0 ? Math.max(0, total - tailBars) : 0;
  const results: IndicatorSeries[] = [];

  for (const cfg of visible) {
    const id = getCanonicalIndicatorId(cfg);
    const label = getIndicatorLabel(cfg);
    const color = getIndicatorColor(cfg);
    const pane = indicatorPane(cfg.type);
    const lines: Record<string, IndicatorPoint[]> = {};
    const histogram: VolumePoint[] = [];

    if (cfg.type === 'sma' || cfg.type === 'ema') {
      const period = Math.max(2, Math.round(Number(cfg.params.period ?? 20)));
      const vals =
        cfg.type === 'sma'
          ? calcSmaDisplay(entry.close, period)
          : calcEmaDisplay(entry.close, period);
      const pts: IndicatorPoint[] = [];
      for (let i = start; i < total; i += 1) {
        pts.push({ time: entry.times[i], value: cleanOptional(vals[i], 2) });
      }
      lines.value = pts;
    } else if (cfg.type === 'rsi') {
      const period = Math.max(2, Math.round(Number(cfg.params.period ?? 14)));
      const vals = calcRsiDisplay(entry.close, period);
      const pts: IndicatorPoint[] = [];
      for (let i = start; i < total; i += 1) {
        pts.push({ time: entry.times[i], value: cleanOptional(vals[i], 2) });
      }
      lines.rsi = pts;
    } else if (cfg.type === 'bb') {
      const period = Math.max(2, Math.round(Number(cfg.params.period ?? 20)));
      const std = Math.max(0.5, Number(cfg.params.std ?? cfg.params.std_dev ?? 2.0));
      const bb = calcBollingerDisplay(entry.close, period, std);
      for (const key of ['upper', 'middle', 'lower'] as const) {
        const arr = bb[key];
        const pts: IndicatorPoint[] = [];
        for (let i = start; i < total; i += 1) {
          pts.push({ time: entry.times[i], value: cleanOptional(arr[i], 2) });
        }
        lines[key] = pts;
      }
    } else if (cfg.type === 'macd') {
      const fast = Math.max(2, Math.round(Number(cfg.params.fast ?? 12)));
      const slow = Math.max(fast + 1, Math.round(Number(cfg.params.slow ?? 26)));
      const signal = Math.max(2, Math.round(Number(cfg.params.signal ?? 9)));
      const m = calcMacdDisplay(entry.close, fast, slow, signal);
      for (const key of ['macd', 'signal'] as const) {
        const arr = m[key];
        const pts: IndicatorPoint[] = [];
        for (let i = start; i < total; i += 1) {
          pts.push({ time: entry.times[i], value: cleanOptional(arr[i], 4) });
        }
        lines[key] = pts;
      }
      for (let i = start; i < total; i += 1) {
        const val = cleanOptional(m.histogram[i], 4);
        histogram.push({
          time: entry.times[i],
          value: val,
          color: val !== null && val >= 0 ? '#4ea88580' : '#d16d6d80',
        });
      }
    } else if (cfg.type === 'volume') {
      const maPeriod = Math.max(2, Math.round(Number(cfg.params.ma_period ?? 20)));
      const vm = calcVolumeDisplay(entry.volume, maPeriod);
      const maPts: IndicatorPoint[] = [];
      for (let i = start; i < total; i += 1) {
        maPts.push({ time: entry.times[i], value: cleanOptional(vm.volumeMa[i], 2) });
        const isUp = entry.close[i] >= entry.open[i];
        histogram.push({
          time: entry.times[i],
          value: cleanOptional(vm.volume[i], 2),
          color: isUp ? '#4ea88570' : '#d16d6d70',
        });
      }
      lines.vol_ma = maPts;
    }

    results.push({
      id,
      type: cfg.type,
      label,
      pane,
      params: { ...cfg.params },
      color,
      lines,
      histogram,
    });
  }
  return results;
}

export function buildMiniIndicators(
  entry: LoadedSymbolData,
  activeIndicators: IndicatorConfig[],
  tailBars = 45,
): MiniIndicatorSeries[] {
  if (entry.count === 0 || activeIndicators.length === 0) return [];
  const visible = activeIndicators
    .filter((ind) => ind.visible !== false)
    .map((ind, idx) => normalizeIndicator(ind, idx));
  if (visible.length === 0) return [];

  const total = entry.count;
  const start = tailBars > 0 ? Math.max(0, total - tailBars) : 0;
  const sliceClean = (arr: Array<number | null>, decimals: number): Array<number | null> => {
    const out: Array<number | null> = [];
    for (let i = start; i < total; i += 1) {
      out.push(cleanOptional(arr[i], decimals));
    }
    return out;
  };

  const output: MiniIndicatorSeries[] = [];
  for (const cfg of visible) {
    const id = getCanonicalIndicatorId(cfg);
    const label = getIndicatorLabel(cfg);
    const color = getIndicatorColor(cfg);
    const pane = indicatorPane(cfg.type);

    if (cfg.type === 'sma' || cfg.type === 'ema' || cfg.type === 'rsi') {
      const defaultPeriod = cfg.type === 'rsi' ? 14 : 20;
      const period = Math.max(2, Math.round(Number(cfg.params.period ?? defaultPeriod)));
      const raw =
        cfg.type === 'sma'
          ? calcSmaDisplay(entry.close, period)
          : cfg.type === 'ema'
            ? calcEmaDisplay(entry.close, period)
            : calcRsiDisplay(entry.close, period);
      const vals = sliceClean(raw, 2);
      output.push({
        id,
        type: cfg.type,
        label,
        pane,
        color,
        values: vals,
        extra_lines: {},
        latest_value: lastNonNull(vals),
      });
    } else if (cfg.type === 'volume') {
      const maPeriod = Math.max(2, Math.round(Number(cfg.params.ma_period ?? 20)));
      const vm = calcVolumeDisplay(entry.volume, maPeriod);
      const vals = sliceClean(vm.volume, 2);
      const volMa = sliceClean(vm.volumeMa, 2);
      const relVol = sliceClean(vm.relVolume, 2);
      output.push({
        id,
        type: cfg.type,
        label,
        pane,
        color,
        values: vals,
        extra_lines: { vol_ma: volMa, rel_volume: relVol },
        latest_value: lastNonNull(relVol),
      });
    } else if (cfg.type === 'macd') {
      const fast = Math.max(2, Math.round(Number(cfg.params.fast ?? 12)));
      const slow = Math.max(fast + 1, Math.round(Number(cfg.params.slow ?? 26)));
      const signal = Math.max(2, Math.round(Number(cfg.params.signal ?? 9)));
      const m = calcMacdDisplay(entry.close, fast, slow, signal);
      const macdVals = sliceClean(m.macd, 4);
      const sigVals = sliceClean(m.signal, 4);
      const histVals = sliceClean(m.histogram, 4);
      output.push({
        id,
        type: cfg.type,
        label,
        pane,
        color,
        values: macdVals,
        extra_lines: { signal: sigVals, histogram: histVals },
        latest_value: lastNonNull(histVals),
      });
    } else if (cfg.type === 'bb') {
      const period = Math.max(2, Math.round(Number(cfg.params.period ?? 20)));
      const std = Math.max(0.5, Number(cfg.params.std ?? cfg.params.std_dev ?? 2.0));
      const bb = calcBollingerDisplay(entry.close, period, std);
      const midVals = sliceClean(bb.middle, 2);
      const upVals = sliceClean(bb.upper, 2);
      const lowVals = sliceClean(bb.lower, 2);
      const pctB = sliceClean(bb.pctB, 3);
      output.push({
        id,
        type: cfg.type,
        label,
        pane,
        color,
        values: midVals,
        extra_lines: { upper: upVals, lower: lowVals },
        latest_value: lastNonNull(pctB),
      });
    }
  }
  return output;
}

export function buildChartStats(
  entry: LoadedSymbolData,
  timeframe: Timeframe,
  dailyMeta?: StaticUniverseMeta,
): ChartStats {
  const n = entry.count;
  if (n === 0) {
    return {
      last_close: 0,
      prev_close: 0,
      change: 0,
      change_pct: 0,
      high_52w: 0,
      low_52w: 0,
      near_52w_high_pct: 0,
      volume: 0,
      avg_volume_20: 0,
      rel_volume: 1,
    };
  }

  const lastClose = roundDec(entry.close[n - 1], 2);
  const prevClose = n >= 2 ? roundDec(entry.close[n - 2], 2) : lastClose;
  const change = roundDec(lastClose - prevClose, 2);
  const changePct = prevClose > 0 ? roundDec((change / prevClose) * 100.0, 2) : 0;

  // Prefer true 52-week high/low from daily metadata when available (matches backend routes_charts.py)
  const high52w =
    timeframe !== '1D' && dailyMeta?.high_52w && dailyMeta.high_52w > 0
      ? roundDec(dailyMeta.high_52w, 2)
      : roundDec(entry.high52w, 2);
  const low52w =
    timeframe !== '1D' && dailyMeta?.low_52w && dailyMeta.low_52w > 0
      ? roundDec(dailyMeta.low_52w, 2)
      : roundDec(entry.low52w, 2);
  const near52wHighPct =
    high52w > 0 ? roundDec(((lastClose / high52w) - 1.0) * 100.0, 2) : 0;

  const vm = calcVolumeDisplay(entry.volume, 20);
  const lastVol = roundDec(vm.volume[n - 1] ?? 0, 2);
  const avgVol = roundDec(vm.volumeMa[n - 1] ?? 0, 2);
  const relVol = roundDec(vm.relVolume[n - 1] ?? 0, 2);

  return {
    last_close: lastClose,
    prev_close: prevClose,
    change,
    change_pct: changePct,
    high_52w: high52w,
    low_52w: low52w,
    near_52w_high_pct: near52wHighPct,
    volume: lastVol,
    avg_volume_20: avgVol,
    rel_volume: relVol,
  };
}
