import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from 'react';
import type { ChartLayout, FeedbackSnapshot, WatchlistItem } from '../types/api';
import { readStoredThemePreference } from '../lib/theme';
import {
  loadStoredFeedback,
  loadStoredLayouts,
  loadStoredWatchlist,
} from '../staticEngine/storage';
import type { User } from 'firebase/auth';
import { isFirebaseConfigured } from './config';
import {
  clearCloudSession,
  hydrateUserCloudState,
  subscribeCloudWatchlist,
  type CloudUserProfile,
} from './cloudSession';
import {
  AuthContext,
  type AuthContextValue,
  type AuthNotice,
  type AuthPromptReason,
  type CloudSyncState,
} from './useAuth';

const IS_STATIC_MODE = import.meta.env.VITE_STATIC_MODE === 'true';
const GUIDE_STORAGE_KEY = 'niftypulse-guide-dismissed';
const AUTH_PROMPT_SEEN_KEY = 'niftypulse-auth-prompt-seen';
const AUTH_HINT_STORAGE_KEY = 'niftypulse_auth_hint_v1';
const ENGAGEMENT_PROMPT_DELAY_MS = 120_000;

let memoryPromptSeen = false;

function readAuthHint(): string | null {
  try {
    return window.localStorage.getItem(AUTH_HINT_STORAGE_KEY);
  } catch {
    return null;
  }
}

function writeAuthHint(value: '1' | '0' | null): void {
  try {
    if (value === null) {
      window.localStorage.removeItem(AUTH_HINT_STORAGE_KEY);
    } else {
      window.localStorage.setItem(AUTH_HINT_STORAGE_KEY, value);
    }
  } catch {
    // ignore storage failure
  }
}

type IndexedDbProbeResult = 'present' | 'absent' | 'unknown';

async function probeFirebaseIndexedDb(): Promise<IndexedDbProbeResult> {
  try {
    if (typeof indexedDB === 'undefined' || typeof indexedDB.databases !== 'function') {
      return 'unknown';
    }
    const dbs = await indexedDB.databases();
    return dbs.some((db) => db.name === 'firebaseLocalStorageDb') ? 'present' : 'absent';
  } catch {
    return 'unknown';
  }
}

function readGuideDismissed(): boolean {
  try {
    return window.localStorage.getItem(GUIDE_STORAGE_KEY) === '1';
  } catch {
    return false;
  }
}

function readAuthPromptSeen(): boolean {
  try {
    return window.localStorage.getItem(AUTH_PROMPT_SEEN_KEY) === '1';
  } catch {
    return memoryPromptSeen;
  }
}

function markAuthPromptSeen(): void {
  try {
    window.localStorage.setItem(AUTH_PROMPT_SEEN_KEY, '1');
  } catch {
    memoryPromptSeen = true;
  }
}

async function gatherGuestData(): Promise<{
  snapshots: FeedbackSnapshot[];
  layouts: ChartLayout[];
  watchlist: WatchlistItem[];
}> {
  if (IS_STATIC_MODE) {
    return {
      snapshots: loadStoredFeedback(),
      layouts: loadStoredLayouts(),
      watchlist: loadStoredWatchlist(),
    };
  }

  try {
    const [fbRes, layRes, wlRes] = await Promise.all([
      fetch('/api/feedback'),
      fetch('/api/layouts'),
      fetch('/api/watchlist'),
    ]);
    const snapshots = fbRes.ok
      ? (((await fbRes.json()) as { items?: FeedbackSnapshot[] }).items ?? [])
      : [];
    const layouts = layRes.ok
      ? (((await layRes.json()) as { items?: ChartLayout[] }).items ?? [])
      : [];
    const watchlist = wlRes.ok
      ? (((await wlRes.json()) as { items?: WatchlistItem[] }).items ?? [])
      : [];
    return { snapshots, layouts, watchlist };
  } catch {
    return { snapshots: [], layouts: [], watchlist: [] };
  }
}

function formatFirestoreError(err: unknown): string {
  const code =
    typeof err === 'object' && err !== null && 'code' in err
      ? String((err as { code?: unknown }).code ?? '')
      : '';

  if (code === 'permission-denied') {
    return 'Cloud Firestore permissions denied this request. Check your account or try again.';
  }
  if (code === 'unavailable' || code === 'failed-precondition') {
    return 'Cloud Firestore is temporarily unavailable. Retry sync shortly.';
  }
  if (err instanceof Error && err.message) {
    return err.message;
  }
  return 'Could not sync your account with Cloud Firestore.';
}

function watchlistSignature(items: WatchlistItem[]): string {
  return items
    .map(
      (item) =>
        `${item.symbol}|${item.timeframe}|${item.created_at}|${item.last_close}|${item.change_pct}`,
    )
    .join('\n');
}

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<User | null>(null);
  const [authReady, setAuthReady] = useState(false);
  const [syncState, setSyncState] = useState<CloudSyncState>('guest');
  const [syncError, setSyncError] = useState<string | null>(null);
  const [cloudProfile, setCloudProfile] = useState<CloudUserProfile | null>(null);
  const [authRevision, setAuthRevision] = useState(0);
  const [watchlistRevision, setWatchlistRevision] = useState(0);
  const [authModalOpen, setAuthModalOpen] = useState(false);
  const [authPromptReason, setAuthPromptReason] = useState<AuthPromptReason | null>(null);
  const [lastNotice, setLastNotice] = useState<AuthNotice | null>(null);

  const runCounterRef = useRef(0);
  const noticeIdRef = useRef(1);
  const prevUidRef = useRef<string | null>(null);
  const authReadyRef = useRef(false);
  const userRef = useRef<User | null>(null);
  const authModalOpenRef = useRef(false);
  const watchlistUnsubRef = useRef<(() => void) | null>(null);
  const authListenerStartedRef = useRef(false);
  const startAuthListenerRef = useRef<((interactive?: boolean) => void) | null>(null);
  const interactiveSignInPendingRef = useRef(false);

  const stopWatchlistListener = useCallback(() => {
    if (watchlistUnsubRef.current) {
      watchlistUnsubRef.current();
      watchlistUnsubRef.current = null;
    }
  }, []);

  const emitNotice = useCallback((text: string, tone: AuthNotice['tone']) => {
    const id = noticeIdRef.current;
    noticeIdRef.current += 1;
    setLastNotice({ id, text, tone });
  }, []);

  const hydrateForUser = useCallback(
    async (firebaseUser: User, announce: boolean, isInteractiveSignIn = false) => {
      const runId = ++runCounterRef.current;
      stopWatchlistListener();
      setSyncState('syncing');
      setSyncError(null);

      try {
        const guest = await gatherGuestData();
        if (runCounterRef.current !== runId) return;

        const hydrated = await hydrateUserCloudState(
          firebaseUser,
          guest.snapshots,
          guest.layouts,
          guest.watchlist,
          readStoredThemePreference(),
          readGuideDismissed(),
          isInteractiveSignIn,
        );
        if (runCounterRef.current !== runId) return;

        setCloudProfile(hydrated.profile);
        setSyncState('synced');
        setSyncError(null);
        authModalOpenRef.current = false;
        setAuthModalOpen(false);
        setAuthRevision((r) => r + 1);

        let lastWatchlistSig = watchlistSignature(hydrated.watchlist);
        void subscribeCloudWatchlist(firebaseUser.uid, (nextItems) => {
          if (runCounterRef.current !== runId) return;
          const nextSig = watchlistSignature(nextItems);
          if (nextSig === lastWatchlistSig) return;
          lastWatchlistSig = nextSig;
          setWatchlistRevision((r) => r + 1);
        })
          .then((unsub) => {
            if (runCounterRef.current !== runId) {
              unsub();
              return;
            }
            watchlistUnsubRef.current = unsub;
          })
          .catch(() => {
            // real-time listener is best-effort; hydration already succeeded
          });

        if (announce) {
          if (hydrated.migratedCount > 0) {
            emitNotice(
              `Signed in and synced ${hydrated.migratedCount} saved items to your account`,
              'success',
            );
          } else {
            emitNotice('Signed in and synced your workspace', 'success');
          }
        }
      } catch (err) {
        if (runCounterRef.current !== runId) return;
        stopWatchlistListener();
        clearCloudSession();
        const message = formatFirestoreError(err);
        setSyncState('error');
        setSyncError(message);
        setAuthRevision((r) => r + 1);
        emitNotice(message, 'error');
      }
    },
    [emitNotice, stopWatchlistListener],
  );

  useEffect(() => {
    if (!isFirebaseConfigured) {
      clearCloudSession();
      authReadyRef.current = true;
      setAuthReady(true);
      setSyncState('guest');
      return;
    }

    let active = true;
    let initialResolved = false;
    let rafId: number | null = null;
    let timerId: number | null = null;
    let idleId: number | null = null;
    let idleTimerId: number | null = null;
    let unsubscribe: (() => void) | null = null;
    authListenerStartedRef.current = false;

    const clearDeferredIdle = () => {
      const win = window as Window & { cancelIdleCallback?: (id: number) => void };
      if (idleId !== null && typeof win.cancelIdleCallback === 'function') {
        win.cancelIdleCallback(idleId);
        idleId = null;
      }
      if (idleTimerId !== null) {
        window.clearTimeout(idleTimerId);
        idleTimerId = null;
      }
    };

    const startAuthListener = (interactive = false) => {
      if (!active) return;
      clearDeferredIdle();
      if (interactive) {
        interactiveSignInPendingRef.current = true;
      }
      if (authListenerStartedRef.current) return;
      authListenerStartedRef.current = true;

      void import('./auth')
        .then(({ subscribeAuthState }) => {
          if (!active) return;
          unsubscribe = subscribeAuthState((nextUser) => {
            if (!active) return;

            const previousUid = prevUidRef.current;
            prevUidRef.current = nextUser?.uid ?? null;
            userRef.current = nextUser;
            authReadyRef.current = true;
            setUser(nextUser);
            setAuthReady(true);

            if (nextUser) {
              writeAuthHint('1');
              markAuthPromptSeen();
              setAuthPromptReason(null);
              const isNewInteractiveSignIn =
                (initialResolved || interactiveSignInPendingRef.current) &&
                previousUid !== nextUser.uid;
              interactiveSignInPendingRef.current = false;
              void hydrateForUser(nextUser, isNewInteractiveSignIn, isNewInteractiveSignIn);
            } else {
              writeAuthHint('0');
              runCounterRef.current += 1;
              stopWatchlistListener();
              clearCloudSession();
              setCloudProfile(null);
              setSyncState('guest');
              setSyncError(null);
              if (previousUid !== null) {
                setAuthRevision((r) => r + 1);
                emitNotice('Signed out. Guest mode is now active.', 'info');
              }
            }
            initialResolved = true;
          });
        })
        .catch(() => {
          if (!active) return;
          authListenerStartedRef.current = false;
          authReadyRef.current = true;
          setAuthReady(true);
          setSyncState('guest');
        });
    };

    startAuthListenerRef.current = startAuthListener;

    const finishAsGuest = () => {
      if (!active || authListenerStartedRef.current) return;
      authReadyRef.current = true;
      setAuthReady(true);
      setSyncState('guest');
    };

    const scheduleBootCheck = () => {
      if (!active) return;
      const hint = readAuthHint();
      if (hint === '1') {
        startAuthListener(false);
        return;
      }
      if (hint === '0') {
        finishAsGuest();
        return;
      }
      // First visit or pre-upgrade returning user: probe IDB non-blockingly before importing firebase-core
      void probeFirebaseIndexedDb().then((probe) => {
        if (!active || authListenerStartedRef.current) return;
        if (probe === 'present') {
          startAuthListener(false);
          return;
        }
        if (probe === 'absent') {
          writeAuthHint('0');
          finishAsGuest();
          return;
        }
        // Browser lacks indexedDB.databases(): run a one-time idle check so returning
        // signed-in users never silently lose their session; result is cached in localStorage.
        const win = window as Window & {
          requestIdleCallback?: (cb: () => void, opts?: { timeout?: number }) => number;
        };
        if (typeof win.requestIdleCallback === 'function') {
          idleId = win.requestIdleCallback(
            () => {
              idleId = null;
              startAuthListener(false);
            },
            { timeout: 2500 },
          );
        } else {
          idleTimerId = window.setTimeout(() => {
            idleTimerId = null;
            startAuthListener(false);
          }, 1500);
        }
      });
    };

    if (typeof window !== 'undefined' && typeof window.requestAnimationFrame === 'function') {
      rafId = window.requestAnimationFrame(() => {
        rafId = null;
        timerId = window.setTimeout(() => {
          timerId = null;
          scheduleBootCheck();
        }, 0);
      });
    } else {
      timerId = window.setTimeout(() => {
        timerId = null;
        scheduleBootCheck();
      }, 0);
    }

    return () => {
      active = false;
      clearDeferredIdle();
      startAuthListenerRef.current = null;
      authListenerStartedRef.current = false;
      runCounterRef.current += 1;
      stopWatchlistListener();
      if (
        rafId !== null &&
        typeof window !== 'undefined' &&
        typeof window.cancelAnimationFrame === 'function'
      ) {
        window.cancelAnimationFrame(rafId);
      }
      if (timerId !== null) {
        window.clearTimeout(timerId);
      }
      if (unsubscribe) {
        unsubscribe();
      }
    };
  }, [hydrateForUser, emitNotice, stopWatchlistListener]);

  const openAuthModal = useCallback(() => {
    startAuthListenerRef.current?.(true);
    markAuthPromptSeen();
    setAuthPromptReason(null);
    authModalOpenRef.current = true;
    setAuthModalOpen(true);
  }, []);

  const closeAuthModal = useCallback(() => {
    markAuthPromptSeen();
    setAuthPromptReason(null);
    authModalOpenRef.current = false;
    setAuthModalOpen(false);
  }, []);

  const promptAuthIfNeeded = useCallback((reason: AuthPromptReason): boolean => {
    if (
      !isFirebaseConfigured ||
      !authReadyRef.current ||
      userRef.current !== null ||
      authModalOpenRef.current ||
      readAuthPromptSeen()
    ) {
      return false;
    }
    startAuthListenerRef.current?.(true);
    markAuthPromptSeen();
    authModalOpenRef.current = true;
    setAuthPromptReason(reason);
    setAuthModalOpen(true);
    return true;
  }, []);

  useEffect(() => {
    if (
      !isFirebaseConfigured ||
      !authReady ||
      user !== null ||
      authModalOpen ||
      readAuthPromptSeen()
    ) {
      return;
    }

    let accumulatedMs = 0;
    let visibleSince: number | null = null;
    let timerId: number | null = null;

    const clearTimer = () => {
      if (timerId !== null) {
        window.clearTimeout(timerId);
        timerId = null;
      }
    };

    const scheduleIfVisible = () => {
      clearTimer();
      if (readAuthPromptSeen()) {
        visibleSince = null;
        return;
      }
      if (document.visibilityState !== 'visible') {
        visibleSince = null;
        return;
      }
      const remaining = ENGAGEMENT_PROMPT_DELAY_MS - accumulatedMs;
      if (remaining <= 0) {
        visibleSince = null;
        promptAuthIfNeeded('engaged');
        return;
      }
      visibleSince = Date.now();
      timerId = window.setTimeout(() => {
        timerId = null;
        if (document.visibilityState !== 'visible') {
          if (visibleSince !== null) {
            accumulatedMs += Math.max(0, Date.now() - visibleSince);
            visibleSince = null;
          }
          return;
        }
        visibleSince = null;
        accumulatedMs = ENGAGEMENT_PROMPT_DELAY_MS;
        promptAuthIfNeeded('engaged');
      }, remaining);
    };

    const handleVisibilityChange = () => {
      if (document.visibilityState === 'visible') {
        if (visibleSince !== null) {
          accumulatedMs += Math.max(0, Date.now() - visibleSince);
          visibleSince = null;
        }
        scheduleIfVisible();
      } else {
        if (visibleSince !== null) {
          accumulatedMs += Math.max(0, Date.now() - visibleSince);
          visibleSince = null;
        }
        clearTimer();
      }
    };

    scheduleIfVisible();
    document.addEventListener('visibilitychange', handleVisibilityChange);

    return () => {
      clearTimer();
      document.removeEventListener('visibilitychange', handleVisibilityChange);
    };
  }, [authReady, user, authModalOpen, promptAuthIfNeeded]);

  const signOut = useCallback(async () => {
    try {
      writeAuthHint('0');
      const { signOutUser } = await import('./auth');
      await signOutUser();
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Sign-out failed';
      emitNotice(msg, 'error');
    }
  }, [emitNotice]);

  const retryCloudSync = useCallback(async () => {
    if (!user) return;
    await hydrateForUser(user, true, false);
  }, [user, hydrateForUser]);

  const value = useMemo<AuthContextValue>(
    () => ({
      user,
      authReady,
      firebaseConfigured: isFirebaseConfigured,
      syncState,
      syncError,
      cloudProfile,
      authRevision,
      watchlistRevision,
      authModalOpen,
      authPromptReason,
      lastNotice,
      openAuthModal,
      closeAuthModal,
      promptAuthIfNeeded,
      signOut,
      retryCloudSync,
    }),
    [
      user,
      authReady,
      syncState,
      syncError,
      cloudProfile,
      authRevision,
      watchlistRevision,
      authModalOpen,
      authPromptReason,
      lastNotice,
      openAuthModal,
      closeAuthModal,
      promptAuthIfNeeded,
      signOut,
      retryCloudSync,
    ],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}
