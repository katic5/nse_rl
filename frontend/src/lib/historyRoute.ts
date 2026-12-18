import type { Timeframe } from '../types/api';

export type ActiveTab = 'chart' | 'for-you' | 'watchlist';

export interface AppRouteState {
  tab: ActiveTab;
  symbol: string;
  timeframe: Timeframe;
  feedTimeframe: Timeframe;
}

const VALID_TIMEFRAMES: ReadonlySet<string> = new Set(['1H', '1D', '1W']);

function normalizeTimeframe(raw: string | undefined, fallback: Timeframe): Timeframe {
  if (!raw) return fallback;
  const upper = raw.trim().toUpperCase();
  return VALID_TIMEFRAMES.has(upper) ? (upper as Timeframe) : fallback;
}

export function buildRouteHash(state: AppRouteState): string {
  if (state.tab === 'for-you') {
    return `#feed/${encodeURIComponent(state.feedTimeframe)}`;
  }
  if (state.tab === 'watchlist') {
    return '#watchlist';
  }
  return `#chart/${encodeURIComponent(state.symbol)}/${encodeURIComponent(state.timeframe)}`;
}

export function parseRouteHash(
  rawHash: string,
  defaults: AppRouteState,
): AppRouteState {
  const cleaned = rawHash.replace(/^#\/?/, '').trim();
  if (!cleaned) return { ...defaults };

  const parts = cleaned.split('/').filter(Boolean);
  const head = (parts[0] ?? '').toLowerCase();

  if (head === 'feed') {
    return {
      ...defaults,
      tab: 'for-you',
      feedTimeframe: normalizeTimeframe(parts[1] ? decodeURIComponent(parts[1]) : undefined, defaults.feedTimeframe),
    };
  }

  if (head === 'watchlist' || head === 'saved' || head === 'snapshots') {
    return {
      ...defaults,
      tab: 'watchlist',
    };
  }

  if (head === 'chart') {
    let nextSymbol = defaults.symbol;
    if (parts[1]) {
      try {
        const decoded = decodeURIComponent(parts[1]).trim();
        if (decoded) nextSymbol = decoded;
      } catch {
        nextSymbol = defaults.symbol;
      }
    }
    const nextTf = normalizeTimeframe(
      parts[2] ? decodeURIComponent(parts[2]) : undefined,
      defaults.timeframe,
    );
    return {
      ...defaults,
      tab: 'chart',
      symbol: nextSymbol,
      timeframe: nextTf,
    };
  }

  return { ...defaults };
}

export function isAppRouteState(value: unknown): value is AppRouteState {
  if (!value || typeof value !== 'object') return false;
  const v = value as Record<string, unknown>;
  return (
    (v.tab === 'chart' || v.tab === 'for-you' || v.tab === 'watchlist') &&
    typeof v.symbol === 'string' &&
    typeof v.timeframe === 'string' &&
    VALID_TIMEFRAMES.has(v.timeframe) &&
    typeof v.feedTimeframe === 'string' &&
    VALID_TIMEFRAMES.has(v.feedTimeframe)
  );
}
