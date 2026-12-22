import type { Timeframe } from '../types/api';

export type ActiveTab = 'chart' | 'for-you' | 'watchlist';
export type FeedViewMode = 'technical' | 'fundamental';

export interface AppRouteState {
  tab: ActiveTab;
  symbol: string;
  timeframe: Timeframe;
  feedTimeframe: Timeframe;
  feedView: FeedViewMode;
}

const VALID_TIMEFRAMES: ReadonlySet<string> = new Set(['1H', '1D', '1W']);

function safeDecode(raw: string | undefined): string | undefined {
  if (!raw) return undefined;
  try {
    return decodeURIComponent(raw);
  } catch {
    return raw;
  }
}

function normalizeTimeframe(raw: string | undefined, fallback: Timeframe): Timeframe {
  if (!raw) return fallback;
  const upper = raw.trim().toUpperCase();
  return VALID_TIMEFRAMES.has(upper) ? (upper as Timeframe) : fallback;
}

function normalizeFeedView(raw: string | undefined, fallback: FeedViewMode): FeedViewMode {
  if (!raw) return fallback;
  const lower = raw.trim().toLowerCase();
  if (lower === 'fundamental' || lower === 'fundamentals') return 'fundamental';
  if (lower === 'technical') return 'technical';
  return fallback;
}

export function buildRouteHash(state: AppRouteState): string {
  if (state.tab === 'for-you') {
    if (state.feedView === 'fundamental') {
      return '#feed/fundamental';
    }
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
    const seg1 = safeDecode(parts[1])?.trim();
    const seg1Lower = seg1?.toLowerCase();

    if (seg1Lower === 'fundamental' || seg1Lower === 'fundamentals') {
      return {
        ...defaults,
        tab: 'for-you',
        feedTimeframe: normalizeTimeframe(safeDecode(parts[2]), defaults.feedTimeframe),
        feedView: 'fundamental',
      };
    }

    if (seg1Lower === 'technical') {
      return {
        ...defaults,
        tab: 'for-you',
        feedTimeframe: normalizeTimeframe(safeDecode(parts[2]), defaults.feedTimeframe),
        feedView: 'technical',
      };
    }

    return {
      ...defaults,
      tab: 'for-you',
      feedTimeframe: normalizeTimeframe(seg1, defaults.feedTimeframe),
      feedView: normalizeFeedView(safeDecode(parts[2]), 'technical'),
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
      const decoded = safeDecode(parts[1])?.trim();
      if (decoded) nextSymbol = decoded;
    }
    const nextTf = normalizeTimeframe(
      safeDecode(parts[2]),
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
    VALID_TIMEFRAMES.has(v.feedTimeframe) &&
    (v.feedView === 'technical' || v.feedView === 'fundamental')
  );
}
