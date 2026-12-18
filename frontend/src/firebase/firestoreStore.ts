import {
  collection,
  deleteDoc,
  doc,
  getDoc,
  getDocs,
  getFirestore,
  onSnapshot,
  orderBy,
  query,
  setDoc,
  type Firestore,
} from 'firebase/firestore';
import type { User } from 'firebase/auth';
import type {
  AssetType,
  CandleBar,
  ChartLayout,
  FeedbackSnapshot,
  IndicatorConfig,
  LayoutCreateRequest,
  LayoutUpdateRequest,
  MiniIndicatorSeries,
  Timeframe,
  WatchlistAddRequest,
  WatchlistItem,
} from '../types/api';
import { firebaseApp } from './app';
import {
  clearCloudSession,
  getActiveCloudUid,
  getCachedCloudLayouts,
  getCachedCloudProfile,
  getCachedCloudSnapshots,
  getCachedCloudWatchlist,
  isCloudSessionActive,
  isCloudWatchlistAvailable,
  lookupCloudFeedback,
  setCachedCloudLayouts,
  setCachedCloudProfile,
  setCachedCloudSnapshots,
  setCachedCloudWatchlist,
  setCloudSessionState,
  setCloudWatchlistAvailable,
  type CloudUserProfile,
  type StoredThemePref,
} from './cloudSession';

export {
  clearCloudSession,
  getActiveCloudUid,
  getCachedCloudLayouts,
  getCachedCloudSnapshots,
  getCachedCloudWatchlist,
  isCloudSessionActive,
  lookupCloudFeedback,
  type CloudUserProfile,
  type StoredThemePref,
};

let firestoreDbInstance: Firestore | null = null;

export function getFirestoreDb(): Firestore | null {
  if (!firebaseApp) return null;
  if (!firestoreDbInstance) {
    firestoreDbInstance = getFirestore(firebaseApp);
  }
  return firestoreDbInstance;
}

function requireDb(): Firestore {
  const db = getFirestoreDb();
  if (!db) {
    throw new Error('Cloud Firestore is not configured in this environment.');
  }
  return db;
}

interface FirestoreSnapshotDoc {
  id: string;
  symbol: string;
  name: string;
  sector: string;
  timeframe: Timeframe;
  action: 'like' | 'dislike';
  window_end: string;
  last_close: number;
  active_indicators: Array<Record<string, unknown>>;
  ohlcv_snapshot: Array<Record<string, unknown>>;
  indicator_snapshot: Array<Record<string, unknown>>;
  feature_vector: number[];
  factor_scores: Record<string, number>;
  created_at: string;
}

interface FirestoreLayoutDoc {
  id: string;
  name: string;
  is_default: boolean;
  timeframe: Timeframe;
  indicators: Array<Record<string, unknown>>;
  chart_options: Record<string, unknown>;
  created_at: string;
  updated_at: string;
}

interface FirestoreWatchlistDoc {
  id: string;
  symbol: string;
  name: string;
  sector: string;
  asset_type: AssetType;
  timeframe: Timeframe;
  last_close: number;
  change_pct: number;
  created_at: string;
}

const CLOUD_FALLBACK_WATCHLIST_PREFIX = 'niftypulse_cloud_fallback_watchlist_v1_';
const MAX_WATCHLIST_ITEMS = 100;
const fallbackMemoryWatchlistByUid = new Map<string, WatchlistItem[]>();

function isPermissionDeniedError(err: unknown): boolean {
  return (
    typeof err === 'object' &&
    err !== null &&
    'code' in err &&
    String((err as { code?: unknown }).code ?? '') === 'permission-denied'
  );
}

function normalizeWatchlistSymbol(raw: string): string {
  return String(raw ?? '')
    .trim()
    .replace(/\s+/g, ' ')
    .toUpperCase()
    .slice(0, 32);
}

function symbolToWatchlistDocId(symbol: string): string {
  const cleaned = normalizeWatchlistSymbol(symbol).replace(
    /[^A-Z0-9-]/g,
    (ch) => `_${ch.charCodeAt(0).toString(16)}_`,
  );
  return `wl-${cleaned || 'SYM'}`.slice(0, 128);
}

function fallbackWatchlistKey(uid: string): string {
  return `${CLOUD_FALLBACK_WATCHLIST_PREFIX}${uid}`;
}

function dedupeWatchlistItems(items: WatchlistItem[]): WatchlistItem[] {
  const seen = new Set<string>();
  const deduped: WatchlistItem[] = [];
  for (const item of items) {
    if (!item || typeof item !== 'object') continue;
    const symbol = normalizeWatchlistSymbol(item.symbol);
    if (!symbol || seen.has(symbol)) continue;
    seen.add(symbol);
    deduped.push({
      ...item,
      symbol,
      name: String(item.name || symbol).trim().slice(0, 160) || symbol,
    });
  }
  return deduped;
}

function compareWatchlistByCreatedDesc(a: WatchlistItem, b: WatchlistItem): number {
  if (b.created_at > a.created_at) return 1;
  if (b.created_at < a.created_at) return -1;
  return 0;
}

function clearFallbackWatchlist(uid: string): void {
  fallbackMemoryWatchlistByUid.delete(uid);
  try {
    window.localStorage.removeItem(fallbackWatchlistKey(uid));
  } catch {
    // ignore storage restrictions
  }
}

function readFallbackWatchlistRaw(uid: string): WatchlistItem[] | null {
  try {
    const raw = window.localStorage.getItem(fallbackWatchlistKey(uid));
    if (!raw) return null;
    const parsed = JSON.parse(raw) as unknown;
    if (!Array.isArray(parsed)) return null;
    return dedupeWatchlistItems(parsed as WatchlistItem[]);
  } catch {
    return null;
  }
}

function writeFallbackWatchlist(uid: string, items: WatchlistItem[]): void {
  fallbackMemoryWatchlistByUid.set(uid, items);
  try {
    window.localStorage.setItem(fallbackWatchlistKey(uid), JSON.stringify(items));
  } catch {
    // quota or privacy mode; per-uid memory fallback still keeps working
  }
}

function loadFallbackWatchlist(uid: string, seedItems?: WatchlistItem[]): WatchlistItem[] {
  const stored = readFallbackWatchlistRaw(uid);
  if (stored !== null) {
    fallbackMemoryWatchlistByUid.set(uid, stored);
    return stored;
  }
  const inMemory = fallbackMemoryWatchlistByUid.get(uid);
  if (inMemory !== undefined) {
    return inMemory;
  }
  if (seedItems && seedItems.length > 0) {
    const seeded = dedupeWatchlistItems(seedItems);
    writeFallbackWatchlist(uid, seeded);
    return seeded;
  }
  fallbackMemoryWatchlistByUid.set(uid, []);
  return [];
}

function upsertFallbackWatchlistItem(uid: string, item: WatchlistItem): WatchlistItem {
  const symbol = normalizeWatchlistSymbol(item.symbol);
  if (!symbol) {
    throw new Error('Watchlist symbol cannot be empty.');
  }
  const existing = loadFallbackWatchlist(uid);
  const normalizedItem: WatchlistItem = {
    ...item,
    symbol,
    name: String(item.name || symbol).trim().slice(0, 160) || symbol,
  };
  const next = [
    normalizedItem,
    ...existing.filter((entry) => normalizeWatchlistSymbol(entry.symbol) !== symbol),
  ];
  writeFallbackWatchlist(uid, next);
  return normalizedItem;
}

function deleteFallbackWatchlistItem(uid: string, symbol: string): boolean {
  const normalized = normalizeWatchlistSymbol(symbol);
  if (!normalized) return false;
  const existing = loadFallbackWatchlist(uid);
  const next = existing.filter((entry) => normalizeWatchlistSymbol(entry.symbol) !== normalized);
  const deleted = next.length !== existing.length;
  if (deleted) {
    writeFallbackWatchlist(uid, next);
  }
  return deleted;
}

function utcNowIso(): string {
  return new Date().toISOString().replace(/\.\d{3}Z$/, 'Z');
}

function generateId(prefix: string): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return `${prefix}-${crypto.randomUUID().slice(0, 12)}`;
  }
  return `${prefix}-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
}

function sanitizeDocId(raw: string | undefined, prefix: string): string {
  const cleaned = (raw ?? '').replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 80);
  return cleaned || generateId(prefix);
}

function safeFinite(v: unknown, fallback = 0): number {
  const n = Number(v);
  return Number.isFinite(n) ? n : fallback;
}

/** Recursively strip undefined keys/values because Firestore rejects undefined. */
function stripUndefined<T>(value: T): T {
  if (Array.isArray(value)) {
    return value.map((item) => (item === undefined ? null : stripUndefined(item))) as unknown as T;
  }
  if (value !== null && typeof value === 'object') {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      if (v !== undefined) {
        out[k] = stripUndefined(v);
      }
    }
    return out as T;
  }
  return value;
}

function clampNum(v: unknown, min: number, max: number, fallback = 0): number {
  const n = safeFinite(v, fallback);
  return Math.max(min, Math.min(max, n));
}

function normalizeIsoTimestamp(raw: unknown): string {
  const str = String(raw ?? '').trim();
  const normalized = str.replace(/^(\d{4}-\d{2}-\d{2})\s+(\d{2}:\d{2}:\d{2})/, '$1T$2');
  if (/^\d{4}-\d{2}-\d{2}(T\d{2}:\d{2}:\d{2}(\.\d{1,9})?(Z|[+-]\d{2}:\d{2})?)?$/.test(normalized)) {
    return normalized.slice(0, 64);
  }
  return utcNowIso();
}

function sanitizePhotoUrl(raw: string | null | undefined): string | null {
  if (!raw) return null;
  const trimmed = raw.trim();
  if (trimmed.length >= 8 && trimmed.length <= 1024 && /^https?:\/\//.test(trimmed)) {
    return trimmed;
  }
  return null;
}

function sanitizeIndicators(list: IndicatorConfig[]): Array<Record<string, unknown>> {
  return list.slice(0, 12).map((ind) => {
    const cleanParams: Record<string, number | string> = {};
    for (const [k, v] of Object.entries(ind.params ?? {}).slice(0, 10)) {
      if (typeof v === 'number' && Number.isFinite(v)) cleanParams[k] = v;
      else if (typeof v === 'string') cleanParams[k] = v;
    }
    const item: Record<string, unknown> = {
      type: ind.type,
      params: cleanParams,
      visible: ind.visible !== false,
    };
    if (ind.id) item.id = String(ind.id).slice(0, 64);
    if (ind.color) item.color = String(ind.color).slice(0, 32);
    if (ind.label) item.label = String(ind.label).slice(0, 64);
    return item;
  });
}

function sanitizeCandles(candles: CandleBar[]): Array<Record<string, unknown>> {
  const tail = candles.length > 120 ? candles.slice(candles.length - 120) : candles;
  return tail.map((c) => ({
    time:
      typeof c.time === 'number'
        ? Math.max(0, Math.min(100000000000, Math.trunc(c.time)))
        : String(c.time).slice(0, 32),
    open: clampNum(c.open, 0, 100000000),
    high: clampNum(c.high, 0, 100000000),
    low: clampNum(c.low, 0, 100000000),
    close: clampNum(c.close, 0, 100000000),
    volume: clampNum(c.volume, 0, 1000000000000),
  }));
}

function sanitizeMiniIndicators(list: MiniIndicatorSeries[]): Array<Record<string, unknown>> {
  return list.slice(0, 12).map((mi) => {
    const extra: Record<string, Array<number | null>> = {};
    for (const [k, arr] of Object.entries(mi.extra_lines ?? {}).slice(0, 6)) {
      extra[k] = (arr ?? []).slice(-120).map((v) => (v !== null && Number.isFinite(v) ? v : null));
    }
    const item: Record<string, unknown> = {
      id: String(mi.id).slice(0, 64),
      type: mi.type,
      label: String(mi.label).slice(0, 64),
      pane: mi.pane,
      values: (mi.values ?? []).slice(-120).map((v) => (v !== null && Number.isFinite(v) ? v : null)),
      extra_lines: extra,
    };
    if (mi.color) item.color = String(mi.color).slice(0, 32);
    if (mi.latest_value !== undefined) {
      item.latest_value =
        mi.latest_value !== null && Number.isFinite(mi.latest_value)
          ? clampNum(mi.latest_value, -1000000000000, 1000000000000)
          : null;
    }
    return item;
  });
}

function sanitizeChartOptions(opts: Record<string, unknown> | undefined): Record<string, unknown> {
  const entries = Object.entries(opts ?? {}).slice(0, 20);
  const out: Record<string, unknown> = {};
  for (const [k, v] of entries) {
    if (v !== undefined) out[k] = stripUndefined(v);
  }
  return out;
}

/** Build exact 14-field Firestore document matching firestore.rules hasOnly(). */
function toFirestoreSnapshotDoc(snapshot: FeedbackSnapshot, docId: string): FirestoreSnapshotDoc {
  const cleanFactors: Record<string, number> = {};
  for (const [k, v] of Object.entries(snapshot.factor_scores ?? {}).slice(0, 20)) {
    cleanFactors[k] = safeFinite(v, 0.5);
  }
  const cleanFeatureVec = (snapshot.feature_vector ?? [])
    .slice(0, 128)
    .map((v) => clampNum(v, -1000000, 1000000));

  return {
    id: docId,
    symbol: String(snapshot.symbol).slice(0, 32),
    name: String(snapshot.name || snapshot.symbol).slice(0, 160),
    sector: String(snapshot.sector || 'Other').slice(0, 120),
    timeframe: snapshot.timeframe,
    action: snapshot.action,
    window_end: normalizeIsoTimestamp(snapshot.window_end),
    last_close: clampNum(snapshot.last_close, 0, 100000000),
    active_indicators: sanitizeIndicators(snapshot.active_indicators ?? []),
    ohlcv_snapshot: sanitizeCandles(snapshot.ohlcv_snapshot ?? []),
    indicator_snapshot: sanitizeMiniIndicators(snapshot.indicator_snapshot ?? []),
    feature_vector: cleanFeatureVec,
    factor_scores: cleanFactors,
    created_at: normalizeIsoTimestamp(snapshot.created_at),
  };
}

function fromFirestoreSnapshotDoc(raw: Record<string, unknown>, docId: string): FeedbackSnapshot {
  const candles = Array.isArray(raw.ohlcv_snapshot) ? (raw.ohlcv_snapshot as CandleBar[]) : [];
  let changePct = 0;
  if (candles.length >= 2) {
    const prev = safeFinite(candles[candles.length - 2]?.close);
    const curr = safeFinite(candles[candles.length - 1]?.close);
    if (prev > 0) changePct = Math.round(((curr - prev) / prev) * 10000) / 100;
  }
  const sector = String(raw.sector ?? 'Other');
  const assetType = sector.toLowerCase().includes('index') ? 'index' : 'stock';

  return {
    id: String(raw.id ?? docId),
    symbol: String(raw.symbol ?? ''),
    name: String(raw.name ?? raw.symbol ?? ''),
    sector,
    asset_type: assetType,
    timeframe: (raw.timeframe as Timeframe) ?? '1D',
    action: raw.action === 'dislike' ? 'dislike' : 'like',
    window_end: String(raw.window_end ?? ''),
    last_close: safeFinite(raw.last_close),
    change_pct: changePct,
    active_indicators: Array.isArray(raw.active_indicators)
      ? (raw.active_indicators as IndicatorConfig[])
      : [],
    ohlcv_snapshot: candles,
    indicator_snapshot: Array.isArray(raw.indicator_snapshot)
      ? (raw.indicator_snapshot as MiniIndicatorSeries[])
      : [],
    feature_vector: Array.isArray(raw.feature_vector)
      ? (raw.feature_vector as number[]).map((v) => safeFinite(v))
      : [],
    factor_scores:
      raw.factor_scores && typeof raw.factor_scores === 'object'
        ? (raw.factor_scores as Record<string, number>)
        : {},
    created_at: String(raw.created_at ?? utcNowIso()),
  };
}

/** Build exact 8-field Firestore document matching firestore.rules hasOnly(). */
function toFirestoreLayoutDoc(layout: ChartLayout, docId: string): FirestoreLayoutDoc {
  const trimmedName = String(layout.name || 'Saved Layout').trim().slice(0, 80) || 'Saved Layout';
  return {
    id: docId,
    name: trimmedName,
    is_default: Boolean(layout.is_default),
    timeframe: layout.timeframe,
    indicators: sanitizeIndicators(layout.indicators ?? []),
    chart_options: sanitizeChartOptions(layout.chart_options),
    created_at: normalizeIsoTimestamp(layout.created_at),
    updated_at: normalizeIsoTimestamp(layout.updated_at),
  };
}

function fromFirestoreLayoutDoc(raw: Record<string, unknown>, docId: string): ChartLayout {
  return {
    id: String(raw.id ?? docId),
    name: String(raw.name ?? 'Saved Layout'),
    is_default: Boolean(raw.is_default),
    timeframe: (raw.timeframe as Timeframe) ?? '1D',
    indicators: Array.isArray(raw.indicators) ? (raw.indicators as IndicatorConfig[]) : [],
    chart_options:
      raw.chart_options && typeof raw.chart_options === 'object'
        ? (raw.chart_options as Record<string, unknown>)
        : {},
    created_at: String(raw.created_at ?? utcNowIso()),
    updated_at: String(raw.updated_at ?? utcNowIso()),
  };
}

/** Build exact 9-field Firestore document matching firestore.rules hasOnly(). */
function toFirestoreWatchlistDoc(item: WatchlistItem, docId: string): FirestoreWatchlistDoc {
  const symbol = normalizeWatchlistSymbol(item.symbol);
  if (!symbol) {
    throw new Error('Watchlist symbol cannot be empty.');
  }
  const name = String(item.name || symbol).trim().slice(0, 160) || symbol;
  return {
    id: docId,
    symbol,
    name,
    sector: String(item.sector ?? 'NSE').slice(0, 120),
    asset_type: item.asset_type === 'index' ? 'index' : 'stock',
    timeframe:
      item.timeframe === '1H' || item.timeframe === '1W' ? item.timeframe : '1D',
    last_close: clampNum(item.last_close, 0, 100000000),
    change_pct: clampNum(item.change_pct, -100, 1000),
    created_at: normalizeIsoTimestamp(item.created_at),
  };
}

function fromFirestoreWatchlistDoc(raw: Record<string, unknown>): WatchlistItem {
  const symbol = normalizeWatchlistSymbol(String(raw.symbol ?? ''));
  return {
    symbol,
    name: String(raw.name ?? symbol).trim() || symbol,
    sector: String(raw.sector ?? 'NSE'),
    asset_type: raw.asset_type === 'index' ? 'index' : 'stock',
    timeframe:
      raw.timeframe === '1H' || raw.timeframe === '1W' ? raw.timeframe : '1D',
    last_close: safeFinite(raw.last_close),
    change_pct: safeFinite(raw.change_pct),
    created_at: String(raw.created_at ?? utcNowIso()),
  };
}

function buildStarterLayouts(): ChartLayout[] {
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

// ---------------------------------------------------------------------------
// Hydration, Guest Migration & Cloud CRUD
// ---------------------------------------------------------------------------

export async function hydrateUserCloudState(
  user: User,
  guestSnapshots: FeedbackSnapshot[],
  guestLayouts: ChartLayout[],
  guestWatchlist: WatchlistItem[],
  localTheme: StoredThemePref,
  localQuickStartDismissed: boolean,
  isInteractiveSignIn = false,
): Promise<{
  profile: CloudUserProfile;
  snapshots: FeedbackSnapshot[];
  layouts: ChartLayout[];
  watchlist: WatchlistItem[];
  migratedCount: number;
}> {
  const db = requireDb();
  const uid = user.uid;
  const userRef = doc(db, 'users', uid);
  const snapsCol = collection(db, 'users', uid, 'snapshots');
  const layoutsCol = collection(db, 'users', uid, 'layouts');
  const watchlistCol = collection(db, 'users', uid, 'watchlist');

  let watchlistReadable = true;
  const [userSnap, snapsSnap, layoutsSnap, watchlistSnap] = await Promise.all([
    getDoc(userRef),
    getDocs(query(snapsCol, orderBy('created_at', 'desc'))),
    getDocs(query(layoutsCol, orderBy('created_at', 'desc'))),
    getDocs(query(watchlistCol, orderBy('created_at', 'desc'))).catch((err) => {
      if (isPermissionDeniedError(err)) {
        watchlistReadable = false;
        return null;
      }
      throw err;
    }),
  ]);

  const now = utcNowIso();
  const existingProfile = userSnap.exists() ? (userSnap.data() as Partial<CloudUserProfile>) : null;

  const themeVal: StoredThemePref =
    existingProfile?.theme === 'light' ||
    existingProfile?.theme === 'dark' ||
    existingProfile?.theme === 'system'
      ? existingProfile.theme
      : localTheme;

  const profile: CloudUserProfile = {
    uid,
    email: user.email ? user.email.slice(0, 320) : null,
    phoneNumber: user.phoneNumber ? user.phoneNumber.slice(0, 32) : null,
    displayName: (user.displayName ?? existingProfile?.displayName ?? null)?.slice(0, 120) ?? null,
    photoURL: sanitizePhotoUrl(user.photoURL ?? existingProfile?.photoURL ?? null),
    theme: themeVal,
    quickStartDismissed:
      typeof existingProfile?.quickStartDismissed === 'boolean'
        ? existingProfile.quickStartDismissed
        : localQuickStartDismissed,
    createdAt: existingProfile?.createdAt ? normalizeIsoTimestamp(existingProfile.createdAt) : now,
    updatedAt: now,
  };

  await setDoc(userRef, profile);

  let snapshots = snapsSnap.docs.map((d) =>
    fromFirestoreSnapshotDoc(d.data() as Record<string, unknown>, d.id),
  );
  let layouts = layoutsSnap.docs.map((d) =>
    fromFirestoreLayoutDoc(d.data() as Record<string, unknown>, d.id),
  );
  let watchlist = watchlistSnap
    ? watchlistSnap.docs
        .map((d) => fromFirestoreWatchlistDoc(d.data() as Record<string, unknown>))
        .filter((item) => item.symbol.length > 0)
    : loadFallbackWatchlist(uid, guestWatchlist);

  let migratedCount = 0;
  const isNewAccount = !existingProfile && snapshots.length === 0 && layouts.length === 0;

  // Seamless first sign-in migration when cloud account is newly created
  if (isNewAccount) {
    const writes: Promise<void>[] = [];
    const migratedSnaps: FeedbackSnapshot[] = [];
    const migratedLayouts: ChartLayout[] = [];

    const snapsToMigrate = guestSnapshots.slice(0, 50);
    for (const snap of snapsToMigrate) {
      const docId = sanitizeDocId(snap.id, 'fb');
      const normalizedSnap: FeedbackSnapshot = { ...snap, id: docId };
      const payload = toFirestoreSnapshotDoc(normalizedSnap, docId);
      writes.push(setDoc(doc(db, 'users', uid, 'snapshots', docId), payload));
      migratedSnaps.push(normalizedSnap);
    }
    migratedCount += migratedSnaps.length;

    const layoutsToSeed = guestLayouts.length > 0 ? guestLayouts.slice(0, 20) : buildStarterLayouts();
    for (const lay of layoutsToSeed) {
      const docId = sanitizeDocId(lay.id, 'layout');
      const normalizedLay: ChartLayout = { ...lay, id: docId };
      const payload = toFirestoreLayoutDoc(normalizedLay, docId);
      writes.push(setDoc(doc(db, 'users', uid, 'layouts', docId), payload));
      migratedLayouts.push(normalizedLay);
    }

    if (writes.length > 0) {
      await Promise.all(writes);
    }

    snapshots = migratedSnaps;
    layouts = migratedLayouts;
  } else if (layouts.length === 0) {
    const starters = buildStarterLayouts();
    await Promise.all(
      starters.map((lay) =>
        setDoc(doc(db, 'users', uid, 'layouts', lay.id), toFirestoreLayoutDoc(lay, lay.id)),
      ),
    );
    layouts = starters;
  }

  // Drain any device-local fallback watchlist entries and merge interactive guest watchlist items
  if (watchlistReadable) {
    const rawFallback = readFallbackWatchlistRaw(uid);
    const hasFallbackEntry = rawFallback !== null || fallbackMemoryWatchlistByUid.has(uid);
    const pendingFallback = rawFallback ?? fallbackMemoryWatchlistByUid.get(uid) ?? [];
    const pendingGuest =
      isInteractiveSignIn || (isNewAccount && watchlist.length === 0) ? guestWatchlist : [];

    const existingSyms = new Set(
      watchlist.map((item) => normalizeWatchlistSymbol(item.symbol)).filter(Boolean),
    );
    const remainingSlots = Math.max(0, MAX_WATCHLIST_ITEMS - watchlist.length);
    const itemsToUpload: Array<{
      docId: string;
      payload: FirestoreWatchlistDoc;
      item: WatchlistItem;
    }> = [];

    for (const candidate of [...pendingFallback, ...pendingGuest]) {
      if (itemsToUpload.length >= remainingSlots) break;
      if (!candidate || typeof candidate !== 'object') continue;
      const sym = normalizeWatchlistSymbol(candidate.symbol);
      if (!sym || existingSyms.has(sym)) continue;
      existingSyms.add(sym);
      const docId = symbolToWatchlistDocId(sym);
      const payload = toFirestoreWatchlistDoc({ ...candidate, symbol: sym }, docId);
      itemsToUpload.push({
        docId,
        payload,
        item: {
          symbol: payload.symbol,
          name: payload.name,
          sector: payload.sector,
          asset_type: payload.asset_type,
          timeframe: payload.timeframe,
          last_close: payload.last_close,
          change_pct: payload.change_pct,
          created_at: payload.created_at,
        },
      });
    }

    if (itemsToUpload.length > 0) {
      try {
        await Promise.all(
          itemsToUpload.map(({ docId, payload }) =>
            setDoc(doc(db, 'users', uid, 'watchlist', docId), payload),
          ),
        );
        watchlist = [...watchlist, ...itemsToUpload.map((entry) => entry.item)].sort(
          compareWatchlistByCreatedDesc,
        );
        migratedCount += itemsToUpload.length;
      } catch (err) {
        if (isPermissionDeniedError(err)) {
          watchlistReadable = false;
          watchlist = loadFallbackWatchlist(uid, [...watchlist, ...pendingGuest]);
        } else {
          throw err;
        }
      }
    }

    if (watchlistReadable && hasFallbackEntry) {
      clearFallbackWatchlist(uid);
    }
  }

  setCloudSessionState({
    activeUid: uid,
    cachedProfile: profile,
    cachedSnapshots: snapshots,
    cachedLayouts: layouts,
    cachedWatchlist: watchlist,
    cloudWatchlistAvailable: watchlistReadable,
  });

  return { profile, snapshots, layouts, watchlist, migratedCount };
}

export async function updateCloudUserPrefs(patch: {
  theme?: StoredThemePref;
  quickStartDismissed?: boolean;
}): Promise<void> {
  const db = getFirestoreDb();
  const uid = getActiveCloudUid();
  const profile = getCachedCloudProfile();
  if (!db || !uid || !profile) return;
  const next: CloudUserProfile = {
    ...profile,
    theme: patch.theme ?? profile.theme,
    quickStartDismissed:
      patch.quickStartDismissed !== undefined
        ? patch.quickStartDismissed
        : profile.quickStartDismissed,
    updatedAt: utcNowIso(),
  };
  setCachedCloudProfile(next);
  await setDoc(doc(db, 'users', uid), next);
}

export async function saveCloudSnapshot(snapshot: FeedbackSnapshot): Promise<FeedbackSnapshot> {
  const db = requireDb();
  const uid = getActiveCloudUid();
  if (!uid) {
    throw new Error('No signed-in Firebase user for cloud snapshot save.');
  }
  const currentSnapshots = getCachedCloudSnapshots();
  const existing = currentSnapshots.find(
    (item) =>
      item.symbol === snapshot.symbol &&
      item.timeframe === snapshot.timeframe &&
      item.window_end === snapshot.window_end,
  );
  const docId = existing ? existing.id : snapshot.id || generateId('fb');
  const now = utcNowIso();
  const saved: FeedbackSnapshot = {
    ...snapshot,
    id: docId,
    created_at: now,
  };

  const payload = toFirestoreSnapshotDoc(saved, docId);
  await setDoc(doc(db, 'users', uid, 'snapshots', docId), payload);
  setCachedCloudSnapshots([saved, ...currentSnapshots.filter((item) => item.id !== docId)]);
  return saved;
}

export async function deleteCloudSnapshot(id: string): Promise<boolean> {
  const db = requireDb();
  const uid = getActiveCloudUid();
  if (!uid) {
    throw new Error('No signed-in Firebase user for cloud snapshot delete.');
  }
  await deleteDoc(doc(db, 'users', uid, 'snapshots', id));
  const currentSnapshots = getCachedCloudSnapshots();
  const nextSnapshots = currentSnapshots.filter((item) => item.id !== id);
  setCachedCloudSnapshots(nextSnapshots);
  return nextSnapshots.length !== currentSnapshots.length;
}

export async function listCloudSnapshotsFresh(): Promise<FeedbackSnapshot[]> {
  const db = getFirestoreDb();
  const uid = getActiveCloudUid();
  if (!db || !uid) return [];
  const snap = await getDocs(
    query(collection(db, 'users', uid, 'snapshots'), orderBy('created_at', 'desc')),
  );
  const nextSnapshots = snap.docs.map((d) =>
    fromFirestoreSnapshotDoc(d.data() as Record<string, unknown>, d.id),
  );
  setCachedCloudSnapshots(nextSnapshots);
  return nextSnapshots;
}

export async function listCloudLayoutsFresh(): Promise<ChartLayout[]> {
  const db = getFirestoreDb();
  const uid = getActiveCloudUid();
  if (!db || !uid) return [];
  const snap = await getDocs(
    query(collection(db, 'users', uid, 'layouts'), orderBy('created_at', 'desc')),
  );
  const nextLayouts = snap.docs.map((d) =>
    fromFirestoreLayoutDoc(d.data() as Record<string, unknown>, d.id),
  );
  setCachedCloudLayouts(nextLayouts);
  return nextLayouts;
}

export async function createCloudLayout(req: LayoutCreateRequest): Promise<ChartLayout> {
  const db = requireDb();
  const uid = getActiveCloudUid();
  if (!uid) {
    throw new Error('No signed-in Firebase user for cloud layout save.');
  }
  const docId = generateId('layout');
  const now = utcNowIso();
  const created: ChartLayout = {
    id: docId,
    name: req.name.trim().slice(0, 80),
    is_default: Boolean(req.is_default),
    timeframe: req.timeframe,
    indicators: req.indicators,
    chart_options: req.chart_options ?? {},
    created_at: now,
    updated_at: now,
  };

  const currentLayouts = getCachedCloudLayouts();
  const writes: Promise<void>[] = [
    setDoc(doc(db, 'users', uid, 'layouts', docId), toFirestoreLayoutDoc(created, docId)),
  ];

  if (created.is_default) {
    for (const prev of currentLayouts) {
      if (prev.is_default) {
        const demoted = { ...prev, is_default: false, updated_at: now };
        writes.push(
          setDoc(
            doc(db, 'users', uid, 'layouts', prev.id),
            toFirestoreLayoutDoc(demoted, prev.id),
          ),
        );
      }
    }
  }

  await Promise.all(writes);
  const adjusted = created.is_default
    ? currentLayouts.map((l) => ({ ...l, is_default: false }))
    : currentLayouts;
  setCachedCloudLayouts([created, ...adjusted]);
  return created;
}

export async function updateCloudLayout(
  id: string,
  req: LayoutUpdateRequest,
): Promise<ChartLayout | null> {
  const db = requireDb();
  const uid = getActiveCloudUid();
  if (!uid) {
    throw new Error('No signed-in Firebase user for cloud layout update.');
  }
  const currentLayouts = getCachedCloudLayouts();
  const existing = currentLayouts.find((l) => l.id === id);
  if (!existing) return null;
  const now = utcNowIso();
  const updated: ChartLayout = {
    ...existing,
    name: req.name !== undefined ? req.name.trim().slice(0, 80) : existing.name,
    is_default: req.is_default !== undefined ? req.is_default : existing.is_default,
    timeframe: req.timeframe ?? existing.timeframe,
    indicators: req.indicators ?? existing.indicators,
    chart_options: req.chart_options ?? existing.chart_options,
    updated_at: now,
  };

  const writes: Promise<void>[] = [
    setDoc(doc(db, 'users', uid, 'layouts', id), toFirestoreLayoutDoc(updated, id)),
  ];
  if (updated.is_default) {
    for (const prev of currentLayouts) {
      if (prev.id !== id && prev.is_default) {
        const demoted = { ...prev, is_default: false, updated_at: now };
        writes.push(
          setDoc(
            doc(db, 'users', uid, 'layouts', prev.id),
            toFirestoreLayoutDoc(demoted, prev.id),
          ),
        );
      }
    }
  }
  await Promise.all(writes);
  setCachedCloudLayouts(
    currentLayouts.map((l) => {
      if (l.id === id) return updated;
      return updated.is_default ? { ...l, is_default: false } : l;
    }),
  );
  return updated;
}

export async function deleteCloudLayout(id: string): Promise<boolean> {
  const db = requireDb();
  const uid = getActiveCloudUid();
  if (!uid) {
    throw new Error('No signed-in Firebase user for cloud layout delete.');
  }
  await deleteDoc(doc(db, 'users', uid, 'layouts', id));
  const currentLayouts = getCachedCloudLayouts();
  const nextLayouts = currentLayouts.filter((l) => l.id !== id);
  setCachedCloudLayouts(nextLayouts);
  return nextLayouts.length !== currentLayouts.length;
}

export async function listCloudWatchlistFresh(): Promise<WatchlistItem[]> {
  const db = getFirestoreDb();
  const uid = getActiveCloudUid();
  if (!db || !uid) return [];
  const currentWatchlist = getCachedCloudWatchlist();
  if (!isCloudWatchlistAvailable()) {
    const fallback = loadFallbackWatchlist(uid, currentWatchlist);
    setCachedCloudWatchlist(fallback);
    return fallback;
  }
  try {
    const snap = await getDocs(
      query(collection(db, 'users', uid, 'watchlist'), orderBy('created_at', 'desc')),
    );
    const nextWatchlist = snap.docs
      .map((d) => fromFirestoreWatchlistDoc(d.data() as Record<string, unknown>))
      .filter((item) => item.symbol.length > 0);
    setCachedCloudWatchlist(nextWatchlist);
    return nextWatchlist;
  } catch (err) {
    if (isPermissionDeniedError(err)) {
      setCloudWatchlistAvailable(false);
      const fallback = loadFallbackWatchlist(uid, currentWatchlist);
      setCachedCloudWatchlist(fallback);
      return fallback;
    }
    throw err;
  }
}

export async function saveCloudWatchlistItem(payload: WatchlistAddRequest): Promise<WatchlistItem> {
  const db = requireDb();
  const uid = getActiveCloudUid();
  if (!uid) {
    throw new Error('No signed-in Firebase user for cloud watchlist save.');
  }
  const symbol = normalizeWatchlistSymbol(payload.symbol);
  if (!symbol) {
    throw new Error('Watchlist symbol cannot be empty.');
  }
  const currentWatchlist = getCachedCloudWatchlist();
  const existing = currentWatchlist.find(
    (item) => normalizeWatchlistSymbol(item.symbol) === symbol,
  );
  const now = utcNowIso();
  const saved: WatchlistItem = {
    symbol,
    name: String(payload.name ?? existing?.name ?? symbol).trim().slice(0, 160) || symbol,
    sector: String(payload.sector ?? existing?.sector ?? 'NSE').slice(0, 120),
    asset_type: payload.asset_type ?? existing?.asset_type ?? 'stock',
    timeframe:
      payload.timeframe === '1H' || payload.timeframe === '1W' || payload.timeframe === '1D'
        ? payload.timeframe
        : (existing?.timeframe ?? '1D'),
    last_close: payload.last_close ?? existing?.last_close ?? 0,
    change_pct: payload.change_pct ?? existing?.change_pct ?? 0,
    created_at: now,
  };

  const docId = symbolToWatchlistDocId(symbol);
  const docPayload = toFirestoreWatchlistDoc(saved, docId);
  const normalizedSaved: WatchlistItem = {
    symbol: docPayload.symbol,
    name: docPayload.name,
    sector: docPayload.sector,
    asset_type: docPayload.asset_type,
    timeframe: docPayload.timeframe,
    last_close: docPayload.last_close,
    change_pct: docPayload.change_pct,
    created_at: docPayload.created_at,
  };

  if (!isCloudWatchlistAvailable()) {
    const localSaved = upsertFallbackWatchlistItem(uid, normalizedSaved);
    setCachedCloudWatchlist(loadFallbackWatchlist(uid));
    return localSaved;
  }

  try {
    await setDoc(doc(db, 'users', uid, 'watchlist', docId), docPayload);
    setCachedCloudWatchlist([
      normalizedSaved,
      ...currentWatchlist.filter((item) => normalizeWatchlistSymbol(item.symbol) !== symbol),
    ]);
    return normalizedSaved;
  } catch (err) {
    if (isPermissionDeniedError(err)) {
      setCloudWatchlistAvailable(false);
      loadFallbackWatchlist(uid, currentWatchlist);
      const localSaved = upsertFallbackWatchlistItem(uid, normalizedSaved);
      setCachedCloudWatchlist(loadFallbackWatchlist(uid));
      return localSaved;
    }
    throw err;
  }
}

export async function deleteCloudWatchlistItem(symbol: string): Promise<boolean> {
  const db = requireDb();
  const uid = getActiveCloudUid();
  if (!uid) {
    throw new Error('No signed-in Firebase user for cloud watchlist delete.');
  }
  const normalized = normalizeWatchlistSymbol(symbol);
  if (!normalized) {
    throw new Error('Watchlist symbol cannot be empty.');
  }
  const currentWatchlist = getCachedCloudWatchlist();
  if (!isCloudWatchlistAvailable()) {
    const deletedLocal = deleteFallbackWatchlistItem(uid, normalized);
    setCachedCloudWatchlist(loadFallbackWatchlist(uid));
    return deletedLocal;
  }

  const docId = symbolToWatchlistDocId(normalized);
  try {
    await deleteDoc(doc(db, 'users', uid, 'watchlist', docId));
    const nextWatchlist = currentWatchlist.filter(
      (item) => normalizeWatchlistSymbol(item.symbol) !== normalized,
    );
    setCachedCloudWatchlist(nextWatchlist);
    return nextWatchlist.length !== currentWatchlist.length;
  } catch (err) {
    if (isPermissionDeniedError(err)) {
      setCloudWatchlistAvailable(false);
      loadFallbackWatchlist(uid, currentWatchlist);
      const deletedLocal = deleteFallbackWatchlistItem(uid, normalized);
      setCachedCloudWatchlist(loadFallbackWatchlist(uid));
      return deletedLocal;
    }
    throw err;
  }
}

export function subscribeCloudWatchlist(
  uid: string,
  onUpdate: (items: WatchlistItem[]) => void,
): () => void {
  const db = getFirestoreDb();
  if (!db || !uid || !isCloudWatchlistAvailable()) {
    return () => {};
  }
  const watchlistQuery = query(
    collection(db, 'users', uid, 'watchlist'),
    orderBy('created_at', 'desc'),
  );
  return onSnapshot(
    watchlistQuery,
    (snap) => {
      if (getActiveCloudUid() !== uid) return;
      const nextItems = snap.docs
        .map((d) => fromFirestoreWatchlistDoc(d.data() as Record<string, unknown>))
        .filter((item) => item.symbol.length > 0);
      setCachedCloudWatchlist(nextItems);
      onUpdate(nextItems);
    },
    (err) => {
      if (isPermissionDeniedError(err)) {
        setCloudWatchlistAvailable(false);
      }
    },
  );
}
