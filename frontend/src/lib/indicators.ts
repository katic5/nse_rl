import type { IndicatorConfig, IndicatorType } from '../types/api';

export interface IndicatorPreset {
  id: string;
  type: IndicatorType;
  label: string;
  description: string;
  params: Record<string, number>;
  color: string;
  category: 'overlay' | 'oscillator';
}

export const INDICATOR_COLORS: Record<string, string> = {
  sma_20: '#cf9545',
  sma_50: '#4f8fc4',
  sma_200: '#9b82c7',
  ema_9: '#cf7484',
  ema_20: '#4ea885',
  ema_50: '#6496c9',
  volume: '#7d8fa6',
  rsi: '#cf9545',
  macd: '#4f8fc4',
  bb: '#828bc9',
};

const EXTRA_LINE_PALETTE = [
  '#cf9545',
  '#4f8fc4',
  '#9b82c7',
  '#4ea885',
  '#cf7484',
  '#7ba865',
  '#4fa3a3',
];

export const INDICATOR_PRESETS: IndicatorPreset[] = [
  {
    id: 'sma_20',
    type: 'sma',
    label: 'MA20',
    description: 'Simple moving average (20)',
    params: { period: 20 },
    color: '#cf9545',
    category: 'overlay',
  },
  {
    id: 'sma_50',
    type: 'sma',
    label: 'MA50',
    description: 'Simple moving average (50)',
    params: { period: 50 },
    color: '#4f8fc4',
    category: 'overlay',
  },
  {
    id: 'sma_200',
    type: 'sma',
    label: 'MA200',
    description: 'Simple moving average (200)',
    params: { period: 200 },
    color: '#9b82c7',
    category: 'overlay',
  },
  {
    id: 'ema_9',
    type: 'ema',
    label: 'EMA9',
    description: 'Exponential moving average (9)',
    params: { period: 9 },
    color: '#cf7484',
    category: 'overlay',
  },
  {
    id: 'ema_20',
    type: 'ema',
    label: 'EMA20',
    description: 'Exponential moving average (20)',
    params: { period: 20 },
    color: '#4ea885',
    category: 'overlay',
  },
  {
    id: 'ema_50',
    type: 'ema',
    label: 'EMA50',
    description: 'Exponential moving average (50)',
    params: { period: 50 },
    color: '#6496c9',
    category: 'overlay',
  },
  {
    id: 'bb_20_2',
    type: 'bb',
    label: 'BB(20,2)',
    description: 'Bollinger Bands (20, 2 std)',
    params: { period: 20, std: 2 },
    color: '#828bc9',
    category: 'overlay',
  },
  {
    id: 'volume_20',
    type: 'volume',
    label: 'Volume',
    description: 'Volume bars with 20-bar baseline',
    params: { ma_period: 20 },
    color: '#7d8fa6',
    category: 'oscillator',
  },
  {
    id: 'rsi_14',
    type: 'rsi',
    label: 'RSI(14)',
    description: 'Relative Strength Index with 30 / 70 / 80 guides',
    params: { period: 14 },
    color: '#cf9545',
    category: 'oscillator',
  },
  {
    id: 'macd_12_26_9',
    type: 'macd',
    label: 'MACD(12,26,9)',
    description: 'MACD line, signal line, and histogram',
    params: { fast: 12, slow: 26, signal: 9 },
    color: '#4f8fc4',
    category: 'oscillator',
  },
];

export const QUICK_INDICES = [
  { symbol: 'NIFTY 50', shortLabel: 'Nifty 50' },
  { symbol: 'NIFTY BANK', shortLabel: 'Nifty Bank' },
  { symbol: 'SENSEX', shortLabel: 'Sensex' },
  { symbol: 'NIFTY NEXT 50', shortLabel: 'Nifty Next 50' },
  { symbol: 'NIFTY MIDCAP 50', shortLabel: 'Nifty Midcap 50' },
  { symbol: 'NIFTY SMLCAP 50', shortLabel: 'Nifty Smlcap 50' },
  { symbol: 'NIFTY IT', shortLabel: 'Nifty IT' },
  { symbol: 'NIFTY AUTO', shortLabel: 'Nifty Auto' },
  { symbol: 'NIFTY REALTY', shortLabel: 'Nifty Realty' },
  { symbol: 'NIFTY PHARMA', shortLabel: 'Nifty Pharma' },
  { symbol: 'NIFTY METAL', shortLabel: 'Nifty Metal' },
  { symbol: 'GOLDBEES', shortLabel: 'Goldbees' },
] as const;

export function getCanonicalIndicatorId(ind: IndicatorConfig): string {
  if (ind.id) return ind.id;
  if (ind.type === 'sma' || ind.type === 'ema') {
    const period = Math.round(Number(ind.params.period ?? 20));
    return `${ind.type}_${period}`;
  }
  if (ind.type === 'rsi') {
    const period = Math.round(Number(ind.params.period ?? 14));
    return `rsi_${period}`;
  }
  if (ind.type === 'macd') {
    const fast = Math.round(Number(ind.params.fast ?? 12));
    const slow = Math.round(Number(ind.params.slow ?? 26));
    const signal = Math.round(Number(ind.params.signal ?? 9));
    return `macd_${fast}_${slow}_${signal}`;
  }
  if (ind.type === 'bb') {
    const period = Math.round(Number(ind.params.period ?? 20));
    const std = Number(ind.params.std ?? 2);
    return `bb_${period}_${std}`;
  }
  const maPeriod = Math.round(Number(ind.params.ma_period ?? 20));
  return `volume_${maPeriod}`;
}

export function getIndicatorLabel(ind: IndicatorConfig): string {
  if (ind.label) return ind.label;
  if (ind.type === 'sma') return `MA${Math.round(Number(ind.params.period ?? 20))}`;
  if (ind.type === 'ema') return `EMA${Math.round(Number(ind.params.period ?? 20))}`;
  if (ind.type === 'rsi') return `RSI(${Math.round(Number(ind.params.period ?? 14))})`;
  if (ind.type === 'macd') {
    const fast = Math.round(Number(ind.params.fast ?? 12));
    const slow = Math.round(Number(ind.params.slow ?? 26));
    const signal = Math.round(Number(ind.params.signal ?? 9));
    return `MACD(${fast},${slow},${signal})`;
  }
  if (ind.type === 'bb') {
    const period = Math.round(Number(ind.params.period ?? 20));
    const std = Number(ind.params.std ?? 2);
    return `BB(${period},${std})`;
  }
  return 'Volume';
}

export function getIndicatorColor(ind: IndicatorConfig, index = 0): string {
  if (ind.color) return ind.color;
  const id = getCanonicalIndicatorId(ind);
  if (INDICATOR_COLORS[id]) return INDICATOR_COLORS[id];
  if (INDICATOR_COLORS[ind.type]) return INDICATOR_COLORS[ind.type];
  return EXTRA_LINE_PALETTE[index % EXTRA_LINE_PALETTE.length];
}

export function normalizeIndicator(ind: IndicatorConfig, index = 0): IndicatorConfig {
  return {
    ...ind,
    id: getCanonicalIndicatorId(ind),
    label: getIndicatorLabel(ind),
    color: getIndicatorColor(ind, index),
    visible: ind.visible ?? true,
  };
}
