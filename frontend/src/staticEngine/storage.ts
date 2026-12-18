import type {
  ChartLayout,
  CurrentFeedback,
  FeedbackSnapshot,
  LayoutCreateRequest,
  LayoutUpdateRequest,
  WatchlistAddRequest,
  WatchlistItem,
} from '../types/api';

const FEEDBACK_KEY = 'niftypulse_static_feedback_v1';
const LAYOUTS_KEY = 'niftypulse_static_layouts_v1';
const WATCHLIST_KEY = 'niftypulse_static_watchlist_v1';

let memoryFeedback: FeedbackSnapshot[] | null = null;
let memoryLayouts: ChartLayout[] | null = null;
let memoryWatchlist: WatchlistItem[] | null = null;

function utcNowIso(): string {
  return new Date().toISOString().replace(/\.\d{3}Z$/, 'Z');
}

function generateId(prefix: string): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return `${prefix}-${crypto.randomUUID().slice(0, 12)}`;
  }
  return `${prefix}-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
}

function createSeedLayouts(): ChartLayout[] {
  const now = utcNowIso();
  return [
    {
      id: 'layout-standard-candlesticks',
      name: 'Standard Candlesticks',
      is_default: true,
      timeframe: '1D',
      indicators: [],
      chart_options: { showGrid: true },
      created_at: now,
      updated_at: now,
    },
    {
      id: 'layout-swing-ma-vol-rsi',
      name: 'Swing MA20/50 + Vol + RSI',
      is_default: false,
      timeframe: '1D',
      indicators: [
        {
          id: 'sma_20',
          type: 'sma',
          params: { period: 20 },
          visible: true,
          color: '#cf9545',
          label: 'MA20',
        },
        {
          id: 'sma_50',
          type: 'sma',
          params: { period: 50 },
          visible: true,
          color: '#4f8fc4',
          label: 'MA50',
        },
        {
          id: 'volume_20',
          type: 'volume',
          params: { ma_period: 20 },
          visible: true,
          color: '#7d8fa6',
          label: 'Volume',
        },
        {
          id: 'rsi_14',
          type: 'rsi',
          params: { period: 14 },
          visible: true,
          color: '#cf9545',
          label: 'RSI(14)',
        },
      ],
      chart_options: { showGrid: true },
      created_at: now,
      updated_at: now,
    },
  ];
}

function readJson<T>(key: string): T | null {
  try {
    const raw = window.localStorage.getItem(key);
    if (!raw) return null;
    return JSON.parse(raw) as T;
  } catch {
    return null;
  }
}

function writeJson(key: string, value: unknown): void {
  try {
    window.localStorage.setItem(key, JSON.stringify(value));
  } catch {
    // quota or privacy mode; memory state still keeps working
  }
}

export function loadStoredFeedback(): FeedbackSnapshot[] {
  const stored = readJson<FeedbackSnapshot[]>(FEEDBACK_KEY);
  if (Array.isArray(stored)) {
    memoryFeedback = stored;
    return stored;
  }
  if (memoryFeedback !== null) return memoryFeedback;
  memoryFeedback = [];
  return [];
}

function saveStoredFeedback(items: FeedbackSnapshot[]): void {
  memoryFeedback = items;
  writeJson(FEEDBACK_KEY, items);
}

export function upsertStoredFeedback(
  snapshot: Omit<FeedbackSnapshot, 'id' | 'created_at'>,
): FeedbackSnapshot {
  const existing = loadStoredFeedback();
  const now = utcNowIso();
  const prev = existing.find(
    (item) =>
      item.symbol === snapshot.symbol &&
      item.timeframe === snapshot.timeframe &&
      item.window_end === snapshot.window_end,
  );

  const saved: FeedbackSnapshot = {
    ...snapshot,
    id: prev ? prev.id : generateId('fb'),
    created_at: now,
  };

  const next = [saved, ...existing.filter((item) => item.id !== saved.id)];
  saveStoredFeedback(next);
  return saved;
}

export function deleteStoredFeedback(id: string): boolean {
  const existing = loadStoredFeedback();
  const next = existing.filter((item) => item.id !== id);
  const deleted = next.length !== existing.length;
  if (deleted) {
    saveStoredFeedback(next);
  }
  return deleted;
}

export function lookupCurrentFeedback(
  symbol: string,
  timeframe: string,
  windowEnd: string,
): CurrentFeedback | null {
  const items = loadStoredFeedback();
  const match = items.find(
    (s) => s.symbol === symbol && s.timeframe === timeframe && s.window_end === windowEnd,
  );
  if (!match) return null;
  return {
    id: match.id,
    action: match.action,
    created_at: match.created_at,
  };
}

export function loadStoredLayouts(): ChartLayout[] {
  const stored = readJson<ChartLayout[]>(LAYOUTS_KEY);
  if (Array.isArray(stored) && stored.length > 0) {
    memoryLayouts = stored;
    return stored;
  }
  if (memoryLayouts !== null && memoryLayouts.length > 0) {
    return memoryLayouts;
  }
  const seeded = createSeedLayouts();
  memoryLayouts = seeded;
  writeJson(LAYOUTS_KEY, seeded);
  return seeded;
}

function saveStoredLayouts(items: ChartLayout[]): void {
  memoryLayouts = items;
  writeJson(LAYOUTS_KEY, items);
}

export function createStoredLayout(payload: LayoutCreateRequest): ChartLayout {
  const existing = loadStoredLayouts();
  const now = utcNowIso();
  const created: ChartLayout = {
    id: generateId('layout'),
    name: payload.name.trim(),
    is_default: Boolean(payload.is_default),
    timeframe: payload.timeframe,
    indicators: payload.indicators,
    chart_options: payload.chart_options ?? {},
    created_at: now,
    updated_at: now,
  };

  const adjusted = created.is_default
    ? existing.map((l) => ({ ...l, is_default: false }))
    : existing;
  const next = [created, ...adjusted];
  saveStoredLayouts(next);
  return created;
}

export function updateStoredLayout(
  id: string,
  payload: LayoutUpdateRequest,
): ChartLayout | null {
  const existing = loadStoredLayouts();
  const target = existing.find((l) => l.id === id);
  if (!target) return null;
  const now = utcNowIso();
  const updated: ChartLayout = {
    ...target,
    name: payload.name !== undefined ? payload.name.trim() : target.name,
    is_default: payload.is_default !== undefined ? payload.is_default : target.is_default,
    timeframe: payload.timeframe ?? target.timeframe,
    indicators: payload.indicators ?? target.indicators,
    chart_options: payload.chart_options ?? target.chart_options,
    updated_at: now,
  };

  const next = existing.map((l) => {
    if (l.id === id) return updated;
    return updated.is_default ? { ...l, is_default: false } : l;
  });
  saveStoredLayouts(next);
  return updated;
}

export function deleteStoredLayout(id: string): boolean {
  const existing = loadStoredLayouts();
  const next = existing.filter((l) => l.id !== id);
  const deleted = next.length !== existing.length;
  if (deleted) {
    saveStoredLayouts(next);
  }
  return deleted;
}

export function loadStoredWatchlist(): WatchlistItem[] {
  const stored = readJson<WatchlistItem[]>(WATCHLIST_KEY);
  if (Array.isArray(stored)) {
    memoryWatchlist = stored;
    return stored;
  }
  if (memoryWatchlist !== null) return memoryWatchlist;
  memoryWatchlist = [];
  return [];
}

function saveStoredWatchlist(items: WatchlistItem[]): void {
  memoryWatchlist = items;
  writeJson(WATCHLIST_KEY, items);
}

function normalizeStoredWatchlistSymbol(raw: string): string {
  return raw.trim().replace(/\s+/g, ' ').toUpperCase();
}

export function upsertStoredWatchlistItem(payload: WatchlistAddRequest): WatchlistItem {
  const symbol = normalizeStoredWatchlistSymbol(payload.symbol);
  if (!symbol) {
    throw new Error('Watchlist symbol cannot be empty.');
  }
  const existing = loadStoredWatchlist();
  const now = utcNowIso();
  const prev = existing.find((item) => normalizeStoredWatchlistSymbol(item.symbol) === symbol);

  const saved: WatchlistItem = {
    symbol,
    name: (payload.name ?? prev?.name ?? symbol).trim() || symbol,
    sector: payload.sector ?? prev?.sector ?? 'NSE',
    asset_type: payload.asset_type ?? prev?.asset_type ?? 'stock',
    timeframe: payload.timeframe ?? prev?.timeframe ?? '1D',
    last_close: payload.last_close ?? prev?.last_close ?? 0,
    change_pct: payload.change_pct ?? prev?.change_pct ?? 0,
    created_at: now,
  };

  const next = [
    saved,
    ...existing.filter((item) => normalizeStoredWatchlistSymbol(item.symbol) !== symbol),
  ];
  saveStoredWatchlist(next);
  return saved;
}

export function deleteStoredWatchlistItem(symbol: string): boolean {
  const normalized = normalizeStoredWatchlistSymbol(symbol);
  if (!normalized) return false;
  const existing = loadStoredWatchlist();
  const next = existing.filter((item) => normalizeStoredWatchlistSymbol(item.symbol) !== normalized);
  const deleted = next.length !== existing.length;
  if (deleted) {
    saveStoredWatchlist(next);
  }
  return deleted;
}
