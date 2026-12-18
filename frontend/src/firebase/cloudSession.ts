import type { User } from 'firebase/auth';
import type {
  ChartLayout,
  CurrentFeedback,
  FeedbackSnapshot,
  LayoutCreateRequest,
  LayoutUpdateRequest,
  WatchlistAddRequest,
  WatchlistItem,
} from '../types/api';

export type StoredThemePref = 'light' | 'dark' | 'system';

export interface CloudUserProfile {
  uid: string;
  email: string | null;
  phoneNumber: string | null;
  displayName: string | null;
  photoURL: string | null;
  theme: StoredThemePref;
  quickStartDismissed: boolean;
  createdAt: string;
  updatedAt: string;
}

export interface CloudSessionState {
  activeUid: string | null;
  cachedProfile: CloudUserProfile | null;
  cachedSnapshots: FeedbackSnapshot[];
  cachedLayouts: ChartLayout[];
  cachedWatchlist: WatchlistItem[];
  cloudWatchlistAvailable: boolean;
}

let activeUid: string | null = null;
let cachedProfile: CloudUserProfile | null = null;
let cachedSnapshots: FeedbackSnapshot[] = [];
let cachedLayouts: ChartLayout[] = [];
let cachedWatchlist: WatchlistItem[] = [];
let cloudWatchlistAvailable = true;

type FirestoreStoreModule = typeof import('./firestoreStore');
let storeModulePromise: Promise<FirestoreStoreModule> | null = null;

function loadFirestoreStore(): Promise<FirestoreStoreModule> {
  if (!storeModulePromise) {
    storeModulePromise = import('./firestoreStore').catch((err) => {
      storeModulePromise = null;
      throw err;
    });
  }
  return storeModulePromise;
}

// ---------------------------------------------------------------------------
// Synchronous Session Accessors (zero Firebase SDK runtime cost)
// ---------------------------------------------------------------------------

export function getActiveCloudUid(): string | null {
  return activeUid;
}

export function isCloudSessionActive(): boolean {
  return activeUid !== null;
}

export function getCachedCloudProfile(): CloudUserProfile | null {
  return cachedProfile;
}

export function getCachedCloudSnapshots(): FeedbackSnapshot[] {
  return cachedSnapshots;
}

export function getCachedCloudLayouts(): ChartLayout[] {
  return cachedLayouts;
}

export function getCachedCloudWatchlist(): WatchlistItem[] {
  return cachedWatchlist;
}

export function isCloudWatchlistAvailable(): boolean {
  return cloudWatchlistAvailable;
}

export function getCloudSessionInternals(): CloudSessionState {
  return {
    activeUid,
    cachedProfile,
    cachedSnapshots,
    cachedLayouts,
    cachedWatchlist,
    cloudWatchlistAvailable,
  };
}

export function setCloudSessionState(next: CloudSessionState): void {
  activeUid = next.activeUid;
  cachedProfile = next.cachedProfile;
  cachedSnapshots = next.cachedSnapshots;
  cachedLayouts = next.cachedLayouts;
  cachedWatchlist = next.cachedWatchlist;
  cloudWatchlistAvailable = next.cloudWatchlistAvailable;
}

export function setCachedCloudProfile(profile: CloudUserProfile | null): void {
  cachedProfile = profile;
}

export function setCachedCloudSnapshots(snapshots: FeedbackSnapshot[]): void {
  cachedSnapshots = snapshots;
}

export function setCachedCloudLayouts(layouts: ChartLayout[]): void {
  cachedLayouts = layouts;
}

export function setCachedCloudWatchlist(watchlist: WatchlistItem[]): void {
  cachedWatchlist = watchlist;
}

export function setCloudWatchlistAvailable(available: boolean): void {
  cloudWatchlistAvailable = available;
}

export function lookupCloudFeedback(
  symbol: string,
  timeframe: string,
  windowEnd: string,
): CurrentFeedback | null {
  if (!activeUid) return null;
  const match = cachedSnapshots.find(
    (s) => s.symbol === symbol && s.timeframe === timeframe && s.window_end === windowEnd,
  );
  if (!match) return null;
  return { id: match.id, action: match.action, created_at: match.created_at };
}

export function clearCloudSession(): void {
  activeUid = null;
  cachedProfile = null;
  cachedSnapshots = [];
  cachedLayouts = [];
  cachedWatchlist = [];
  cloudWatchlistAvailable = true;
}

// ---------------------------------------------------------------------------
// Lazy Firestore Proxies (downloads firebase-firestore ONLY when invoked)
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
  const store = await loadFirestoreStore();
  return store.hydrateUserCloudState(
    user,
    guestSnapshots,
    guestLayouts,
    guestWatchlist,
    localTheme,
    localQuickStartDismissed,
    isInteractiveSignIn,
  );
}

export async function updateCloudUserPrefs(patch: {
  theme?: StoredThemePref;
  quickStartDismissed?: boolean;
}): Promise<void> {
  if (!activeUid || !cachedProfile) return;
  const store = await loadFirestoreStore();
  return store.updateCloudUserPrefs(patch);
}

export async function saveCloudSnapshot(snapshot: FeedbackSnapshot): Promise<FeedbackSnapshot> {
  const store = await loadFirestoreStore();
  return store.saveCloudSnapshot(snapshot);
}

export async function deleteCloudSnapshot(id: string): Promise<boolean> {
  const store = await loadFirestoreStore();
  return store.deleteCloudSnapshot(id);
}

export async function listCloudSnapshotsFresh(): Promise<FeedbackSnapshot[]> {
  if (!activeUid) return [];
  const store = await loadFirestoreStore();
  return store.listCloudSnapshotsFresh();
}

export async function listCloudLayoutsFresh(): Promise<ChartLayout[]> {
  if (!activeUid) return [];
  const store = await loadFirestoreStore();
  return store.listCloudLayoutsFresh();
}

export async function createCloudLayout(req: LayoutCreateRequest): Promise<ChartLayout> {
  const store = await loadFirestoreStore();
  return store.createCloudLayout(req);
}

export async function updateCloudLayout(
  id: string,
  req: LayoutUpdateRequest,
): Promise<ChartLayout | null> {
  const store = await loadFirestoreStore();
  return store.updateCloudLayout(id, req);
}

export async function deleteCloudLayout(id: string): Promise<boolean> {
  const store = await loadFirestoreStore();
  return store.deleteCloudLayout(id);
}

export async function listCloudWatchlistFresh(): Promise<WatchlistItem[]> {
  if (!activeUid) return [];
  const store = await loadFirestoreStore();
  return store.listCloudWatchlistFresh();
}

export async function saveCloudWatchlistItem(payload: WatchlistAddRequest): Promise<WatchlistItem> {
  const store = await loadFirestoreStore();
  return store.saveCloudWatchlistItem(payload);
}

export async function deleteCloudWatchlistItem(symbol: string): Promise<boolean> {
  const store = await loadFirestoreStore();
  return store.deleteCloudWatchlistItem(symbol);
}

export async function subscribeCloudWatchlist(
  uid: string,
  onUpdate: (items: WatchlistItem[]) => void,
): Promise<() => void> {
  if (!uid || activeUid !== uid || !cloudWatchlistAvailable) {
    return () => {};
  }
  const store = await loadFirestoreStore();
  if (activeUid !== uid || !cloudWatchlistAvailable) {
    return () => {};
  }
  return store.subscribeCloudWatchlist(uid, onUpdate);
}
