import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Bookmark,
  Compass,
  Database,
  Home,
  Moon,
  RefreshCw,
  RotateCcw,
  Search,
  Send,
  Sun,
  ThumbsDown,
  ThumbsUp,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { api } from './api/client';
import type {
  ChartLayout,
  ChartResponse,
  CurrentFeedback,
  FeedbackAction,
  FeedbackSnapshot,
  ForYouItem,
  ForYouResponse,
  HealthResponse,
  IndicatorConfig,
  SimilarMatch,
  SimilarResponse,
  Timeframe,
  UniverseItem,
  UniverseResponse,
  WatchlistAddRequest,
  WatchlistItem,
} from './types/api';
import {
  QUICK_INDICES,
  getCanonicalIndicatorId,
  getIndicatorColor,
  getIndicatorLabel,
  normalizeIndicator,
} from './lib/indicators';
import {
  formatDateShort,
  formatPct,
  formatPrice,
} from './lib/format';
import { useColorScheme } from './lib/theme';
import type { TradingViewChartHandle } from './components/TradingViewChart';
import { ChartCanvasActions } from './components/ChartCanvasActions';
import { IndicatorsPopover } from './components/IndicatorsPopover';
import { LayoutsControl } from './components/LayoutsControl';
import { BrandLogo } from './components/BrandLogo';
import { StockLogo } from './components/StockLogo';
import { AccountMenu } from './components/AccountMenu';
import { MobileHeaderMenu } from './components/MobileHeaderMenu';
import { useAuth } from './firebase/useAuth';
import {
  getCachedCloudWatchlist,
  isCloudSessionActive,
  updateCloudUserPrefs,
} from './firebase/cloudSession';
import {
  buildRouteHash,
  isAppRouteState,
  parseRouteHash,
  type ActiveTab,
  type AppRouteState,
  type FeedViewMode,
} from './lib/historyRoute';
import { shareChartSetup } from './lib/shareChart';
import { clearFundamentalsCache } from './lib/useFundamentals';

interface ToastMessage {
  id: number;
  text: string;
  tone: 'info' | 'success' | 'error';
}

const TradingViewChart = lazy(() =>
  import('./components/TradingViewChart').then((m) => ({ default: m.TradingViewChart })),
);
const SimilarSetupsPanel = lazy(() =>
  import('./components/SimilarSetupsPanel').then((m) => ({ default: m.SimilarSetupsPanel })),
);
const ForYouView = lazy(() =>
  import('./components/ForYouView').then((m) => ({ default: m.ForYouView })),
);
const WatchlistView = lazy(() =>
  import('./components/WatchlistView').then((m) => ({ default: m.WatchlistView })),
);
const SymbolSearchDialog = lazy(() =>
  import('./components/SymbolSearchDialog').then((m) => ({ default: m.SymbolSearchDialog })),
);
const AuthModal = lazy(() =>
  import('./components/AuthModal').then((m) => ({ default: m.AuthModal })),
);

const DEFAULT_SYMBOL = 'NIFTY 50';
const DEFAULT_TIMEFRAME: Timeframe = '1D';
const FEED_PAGE_SIZE = 24;
const GUIDE_STORAGE_KEY = 'niftypulse-guide-dismissed';
const DEFAULT_ROUTE: AppRouteState = {
  tab: 'chart',
  symbol: DEFAULT_SYMBOL,
  timeframe: DEFAULT_TIMEFRAME,
  feedTimeframe: DEFAULT_TIMEFRAME,
  feedView: 'technical',
};

function getInitialRoute(): AppRouteState {
  if (typeof window === 'undefined') return { ...DEFAULT_ROUTE };
  return parseRouteHash(window.location.hash, DEFAULT_ROUTE);
}

function readGuideDismissed(): boolean {
  try {
    return window.localStorage.getItem(GUIDE_STORAGE_KEY) === '1';
  } catch {
    return false;
  }
}

export function App() {
  const { resolvedTheme, toggleTheme, applyThemePreference } = useColorScheme();
  const {
    syncState,
    cloudProfile,
    authRevision,
    watchlistRevision,
    authModalOpen,
    lastNotice,
    promptAuthIfNeeded,
  } = useAuth();
  const [initialRoute] = useState<AppRouteState>(() => getInitialRoute());

  // Navigation state (initialized from URL hash for deep-link & Back/Forward support)
  const [activeTab, setActiveTab] = useState<ActiveTab>(initialRoute.tab);
  const tabRefs = useRef<Record<ActiveTab, HTMLButtonElement | null>>({
    chart: null,
    'for-you': null,
    watchlist: null,
  });

  // First-time quick guide state
  const [guideDismissed, setGuideDismissed] = useState<boolean>(() => readGuideDismissed());

  // Chart workspace state (Defaults to NIFTY 50, 1D, standard candlesticks with 0 indicators)
  const [symbol, setSymbol] = useState<string>(initialRoute.symbol);
  const [timeframe, setTimeframe] = useState<Timeframe>(initialRoute.timeframe);
  const [activeIndicators, setActiveIndicators] = useState<IndicatorConfig[]>([]);
  const [activeLayoutId, setActiveLayoutId] = useState<string | null>(null);

  // Market & metadata state
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [universe, setUniverse] = useState<UniverseItem[]>([]);
  const [layouts, setLayouts] = useState<ChartLayout[]>([]);
  const [searchOpen, setSearchOpen] = useState(false);
  const [syncingBhavcopy, setSyncingBhavcopy] = useState(false);

  // Main chart & Similar Setups data
  const [chartData, setChartData] = useState<ChartResponse | null>(null);
  const [chartLoading, setChartLoading] = useState<boolean>(initialRoute.tab === 'chart');
  const [chartError, setChartError] = useState<string | null>(null);
  const [chartRefreshNonce, setChartRefreshNonce] = useState(0);

  const [similarData, setSimilarData] = useState<SimilarResponse | null>(null);
  const [similarLoading, setSimilarLoading] = useState<boolean>(initialRoute.tab === 'chart');
  const [similarError, setSimilarError] = useState<string | null>(null);
  const [similarRefreshNonce, setSimilarRefreshNonce] = useState(0);

  // Feed state (full-universe paginated stocks-only ranking; defaults to pure candlesticks with 0 indicators)
  const [forYouTimeframe, setForYouTimeframe] = useState<Timeframe>(initialRoute.feedTimeframe);
  const [feedView, setFeedView] = useState<FeedViewMode>(initialRoute.feedView);
  const [feedIndicators, setFeedIndicators] = useState<IndicatorConfig[]>([]);
  const [forYouData, setForYouData] = useState<ForYouResponse | null>(null);
  const [forYouLoading, setForYouLoading] = useState(false);
  const [forYouLoadingMore, setForYouLoadingMore] = useState(false);
  const [forYouDirty, setForYouDirty] = useState(false);
  const [forYouError, setForYouError] = useState<string | null>(null);
  const [forYouRefreshNonce, setForYouRefreshNonce] = useState(0);
  const feedSessionRef = useRef(0);
  const feedLoadMoreLockRef = useRef(false);
  const feedNextOffsetRef = useRef(0);
  const pendingPinnedFeedRef = useRef<{ symbol: string; template: ForYouItem | null } | null>(null);
  const [hasVisitedChart, setHasVisitedChart] = useState<boolean>(initialRoute.tab === 'chart');
  const [hasVisitedFeed, setHasVisitedFeed] = useState<boolean>(initialRoute.tab === 'for-you');
  const [hasVisitedWatchlist, setHasVisitedWatchlist] = useState<boolean>(
    initialRoute.tab === 'watchlist',
  );
  const hasVisitedChartRef = useRef<boolean>(initialRoute.tab === 'chart');
  const hasVisitedFeedRef = useRef<boolean>(initialRoute.tab === 'for-you');
  const hasVisitedWatchlistRef = useRef<boolean>(initialRoute.tab === 'watchlist');
  const fullUniverseLoadedRef = useRef(false);
  const fullUniversePromiseRef = useRef<Promise<void> | null>(null);
  const backgroundPrefetchedRef = useRef(false);

  // Feedback snapshots (for Feed taste engine & onboarding) and Watchlist state
  const [snapshots, setSnapshots] = useState<FeedbackSnapshot[]>([]);
  const [watchlist, setWatchlist] = useState<WatchlistItem[]>([]);
  const [watchlistLoading, setWatchlistLoading] = useState(true);
  const [pendingWatchlistSymbol, setPendingWatchlistSymbol] = useState<string | null>(null);
  const pendingWatchlistRef = useRef<string | null>(null);

  // Browser history & per-tab scroll preservation refs
  const routeRef = useRef<AppRouteState>(initialRoute);
  const tabWindowScrollRef = useRef<Record<ActiveTab, number>>({
    chart: 0,
    'for-you': 0,
    watchlist: 0,
  });
  const similarScrollTopRef = useRef(0);

  // Feedback mutation lock + toasts
  const [pendingFeedbackKey, setPendingFeedbackKey] = useState<string | null>(null);
  const [toasts, setToasts] = useState<ToastMessage[]>([]);
  const toastIdRef = useRef(1);
  const handledNoticeIdRef = useRef<number>(0);
  const chartHandleRef = useRef<TradingViewChartHandle | null>(null);

  const pushToast = useCallback((text: string, tone: ToastMessage['tone'] = 'info') => {
    const id = toastIdRef.current;
    toastIdRef.current += 1;
    setToasts((prev) => [...prev.slice(-2), { id, text, tone }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((item) => item.id !== id));
    }, 3400);
  }, []);

  useEffect(() => {
    if (!lastNotice || lastNotice.id === handledNoticeIdRef.current) return;
    handledNoticeIdRef.current = lastNotice.id;
    pushToast(lastNotice.text, lastNotice.tone);
  }, [lastNotice, pushToast]);

  // Apply cloud UI preferences when user profile finishes hydrating
  useEffect(() => {
    if (syncState !== 'synced' || !cloudProfile) return;
    applyThemePreference(cloudProfile.theme);
    setGuideDismissed(cloudProfile.quickStartDismissed);
    try {
      if (cloudProfile.quickStartDismissed) {
        window.localStorage.setItem(GUIDE_STORAGE_KEY, '1');
      } else {
        window.localStorage.removeItem(GUIDE_STORAGE_KEY);
      }
    } catch {
      // ignore storage failure
    }
  }, [syncState, cloudProfile, applyThemePreference]);

  const handleToggleTheme = useCallback(() => {
    const nextPref = toggleTheme();
    if (isCloudSessionActive()) {
      void updateCloudUserPrefs({ theme: nextPref }).catch(() => {
        // local toggle already succeeded
      });
    }
  }, [toggleTheme]);

  const dismissGuide = useCallback(() => {
    setGuideDismissed(true);
    try {
      window.localStorage.setItem(GUIDE_STORAGE_KEY, '1');
    } catch {
      // ignore storage failure
    }
    if (isCloudSessionActive()) {
      void updateCloudUserPrefs({ quickStartDismissed: true }).catch(() => {
        // local dismissal already succeeded
      });
    }
  }, []);

  const navigate = useCallback(
    (patch: Partial<AppRouteState>, historyMode: 'push' | 'replace' | 'none' = 'push') => {
      const prev = routeRef.current;
      const next: AppRouteState = { ...prev, ...patch };

      if (next.tab !== prev.tab) {
        tabWindowScrollRef.current[prev.tab] = window.scrollY;
        if (prev.tab === 'chart') {
          const simEl = document.querySelector('.similar-list');
          if (simEl) similarScrollTopRef.current = simEl.scrollTop;
        }
        if (next.tab === 'chart') {
          hasVisitedChartRef.current = true;
          setHasVisitedChart(true);
        }
        if (next.tab === 'for-you') {
          hasVisitedFeedRef.current = true;
          setHasVisitedFeed(true);
        }
        if (next.tab === 'watchlist') {
          hasVisitedWatchlistRef.current = true;
          setHasVisitedWatchlist(true);
        }
      }

      routeRef.current = next;

      if (next.tab !== prev.tab) setActiveTab(next.tab);
      if (next.symbol !== prev.symbol) setSymbol(next.symbol);
      if (next.timeframe !== prev.timeframe) setTimeframe(next.timeframe);
      if (next.feedTimeframe !== prev.feedTimeframe) setForYouTimeframe(next.feedTimeframe);
      if (next.feedView !== prev.feedView) setFeedView(next.feedView);

      if (historyMode !== 'none') {
        const nextHash = buildRouteHash(next);
        try {
          if (historyMode === 'push') {
            if (window.location.hash !== nextHash) {
              window.history.pushState(next, '', nextHash);
            }
          } else {
            window.history.replaceState(next, '', nextHash);
          }
        } catch {
          // ignore history API restrictions
        }
      }

      if (next.tab !== prev.tab) {
        const targetScroll = tabWindowScrollRef.current[next.tab] ?? 0;
        const targetSimScroll = similarScrollTopRef.current;
        requestAnimationFrame(() => {
          window.scrollTo({ top: targetScroll, behavior: 'auto' });
          if (next.tab === 'chart') {
            const simEl = document.querySelector('.similar-list');
            if (simEl) simEl.scrollTop = targetSimScroll;
          }
        });
      }
    },
    [],
  );

  // Initialize browser history state & wire Back/Forward popstate navigation
  useEffect(() => {
    try {
      window.history.replaceState(
        routeRef.current,
        '',
        buildRouteHash(routeRef.current),
      );
    } catch {
      // ignore history API restrictions
    }

    const onPopState = (event: PopStateEvent) => {
      const restored = isAppRouteState(event.state)
        ? event.state
        : parseRouteHash(window.location.hash, routeRef.current);
      navigate(restored, 'none');
    };

    const onHashChange = () => {
      const parsed = parseRouteHash(window.location.hash, routeRef.current);
      const cur = routeRef.current;
      if (
        parsed.tab === cur.tab &&
        parsed.symbol === cur.symbol &&
        parsed.timeframe === cur.timeframe &&
        parsed.feedTimeframe === cur.feedTimeframe &&
        parsed.feedView === cur.feedView
      ) {
        return;
      }
      navigate(parsed, 'none');
    };

    window.addEventListener('popstate', onPopState);
    window.addEventListener('hashchange', onHashChange);
    return () => {
      window.removeEventListener('popstate', onPopState);
      window.removeEventListener('hashchange', onHashChange);
    };
  }, [navigate]);

  // Update document title for accessibility (SPA title management)
  useEffect(() => {
    if (activeTab === 'chart') {
      document.title = `${symbol} (${timeframe}) | NiftyPulse`;
    } else if (activeTab === 'for-you') {
      document.title =
        feedView === 'fundamental' ? 'Feed · Fundamental | NiftyPulse' : 'Feed | NiftyPulse';
    } else {
      document.title = 'Watchlist | NiftyPulse';
    }
  }, [activeTab, symbol, timeframe, feedView]);

  // Global keyboard shortcut: "/" opens Symbol Search
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== '/' || e.metaKey || e.ctrlKey || e.altKey) return;
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable)
      ) {
        return;
      }
      e.preventDefault();
      setSearchOpen(true);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const ensureFullUniverse = useCallback((force = false) => {
    if (!force && (fullUniverseLoadedRef.current || fullUniversePromiseRef.current)) return;

    const pending = api
      .getUniverse({ limit: 600 })
      .then((u) => {
        fullUniverseLoadedRef.current = true;
        setUniverse(u.items);
      })
      .catch(() => {
        // keep quick index strip if background universe fetch fails
      })
      .finally(() => {
        if (fullUniversePromiseRef.current === pending) {
          fullUniversePromiseRef.current = null;
        }
      });

    fullUniversePromiseRef.current = pending;
  }, []);

  // Initial load: health, quick index universe (when on Chart tab), layouts, feedback snapshots, watchlist
  const loadInitialMetadata = useCallback(async () => {
    setWatchlistLoading(true);
    try {
      const [h, u, l, fb, wl] = await Promise.all([
        api.getHealth(),
        hasVisitedChartRef.current
          ? api.getQuickUniverse()
          : Promise.resolve<UniverseResponse | null>(null),
        api.listLayouts(),
        api.listFeedback(),
        api.listWatchlist(),
      ]);
      setHealth(h);
      if (u && !fullUniverseLoadedRef.current) {
        setUniverse(u.items);
      }
      setLayouts(l.items);
      setSnapshots(fb.items);
      setWatchlist(wl.items);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Unable to reach market API';
      pushToast(msg, 'error');
    } finally {
      setWatchlistLoading(false);
    }
  }, [pushToast]);

  useEffect(() => {
    void loadInitialMetadata();
  }, [loadInitialMetadata]);

  // Immediately fetch full 600-symbol universe when Search or Watchlist needs it
  // (Feed defers meta.json until after initial paint or until "Read more" dialog opens)
  useEffect(() => {
    if (searchOpen || activeTab === 'watchlist') {
      ensureFullUniverse();
    }
  }, [searchOpen, activeTab, ensureFullUniverse]);

  // Fetch quick index strip if user navigates from Feed/Watchlist to Chart before full universe warmed
  useEffect(() => {
    if (activeTab !== 'chart' || fullUniverseLoadedRef.current || universe.length > 0) return;
    let cancelled = false;
    void api
      .getQuickUniverse()
      .then((u) => {
        if (!cancelled && !fullUniverseLoadedRef.current) {
          setUniverse(u.items);
        }
      })
      .catch(() => {
        // non-fatal; ensureFullUniverse will fill on idle
      });
    return () => {
      cancelled = true;
    };
  }, [activeTab, universe.length]);

  const activeInitialViewReady =
    activeTab === 'chart'
      ? !chartLoading && !similarLoading
      : activeTab === 'for-you'
        ? !forYouLoading && forYouData !== null
        : !watchlistLoading;

  // Lazily warm full universe & static market bundles after active initial view paints
  useEffect(() => {
    if (!activeInitialViewReady) return;
    if (fullUniverseLoadedRef.current && backgroundPrefetchedRef.current) return;

    let cancelled = false;
    let rafId1: number | null = null;
    let rafId2: number | null = null;
    let idleHandle: number | null = null;
    let timeoutHandle: number | null = null;

    const isFundamentalLanding = activeTab === 'for-you' && feedView === 'fundamental';
    const warmupTf = activeTab === 'for-you' ? forYouTimeframe : timeframe;

    const runWarmup = () => {
      if (cancelled) return;
      if (!backgroundPrefetchedRef.current && !isFundamentalLanding) {
        backgroundPrefetchedRef.current = true;
        api.prefetchBackgroundData(warmupTf);
      }
      ensureFullUniverse();
    };

    const scheduleWarmup = () => {
      if (cancelled) return;
      const win = window as Window & {
        requestIdleCallback?: (cb: () => void, opts?: { timeout?: number }) => number;
        cancelIdleCallback?: (id: number) => void;
      };
      if (typeof win.requestIdleCallback === 'function') {
        idleHandle = win.requestIdleCallback(runWarmup, { timeout: 1500 });
      } else {
        timeoutHandle = window.setTimeout(runWarmup, 150);
      }
    };

    if (typeof window !== 'undefined' && typeof window.requestAnimationFrame === 'function') {
      rafId1 = window.requestAnimationFrame(() => {
        rafId1 = null;
        rafId2 = window.requestAnimationFrame(() => {
          rafId2 = null;
          scheduleWarmup();
        });
      });
    } else {
      scheduleWarmup();
    }

    return () => {
      cancelled = true;
      if (typeof window !== 'undefined' && typeof window.cancelAnimationFrame === 'function') {
        if (rafId1 !== null) window.cancelAnimationFrame(rafId1);
        if (rafId2 !== null) window.cancelAnimationFrame(rafId2);
      }
      const win = window as Window & { cancelIdleCallback?: (id: number) => void };
      if (idleHandle !== null && typeof win.cancelIdleCallback === 'function') {
        win.cancelIdleCallback(idleHandle);
      }
      if (timeoutHandle !== null) {
        window.clearTimeout(timeoutHandle);
      }
    };
  }, [activeInitialViewReady, activeTab, feedView, timeframe, forYouTimeframe, ensureFullUniverse]);

  // Refresh user-scoped layouts, snapshots, watchlist, and recommendations whenever auth state changes
  useEffect(() => {
    if (authRevision === 0) return;
    let cancelled = false;
    void Promise.all([api.listLayouts(), api.listFeedback(), api.listWatchlist()])
      .then(([l, fb, wl]) => {
        if (cancelled) return;
        setLayouts(l.items);
        setSnapshots(fb.items);
        setWatchlist(wl.items);
        setActiveLayoutId(null);
        setChartRefreshNonce((n) => n + 1);
        setSimilarRefreshNonce((n) => n + 1);
        setForYouRefreshNonce((n) => n + 1);
      })
      .catch(() => {
        // notice already handled by AuthContext if sync errored
      });
    return () => {
      cancelled = true;
    };
  }, [authRevision]);

  // Gate Home chart & Similar Setups until user visits the Home tab (avoids hidden canvases/fetches on /#feed/*)
  const chartEnabled = activeTab === 'chart' || hasVisitedChart;

  // Fetch main chart whenever symbol, timeframe, or activeIndicators change
  useEffect(() => {
    if (!chartEnabled) return;
    const controller = new AbortController();
    setChartLoading(true);
    setChartError(null);

    api
      .getChart(symbol, timeframe, activeIndicators, 180, controller.signal)
      .then((res) => {
        setChartData(res);
        setChartLoading(false);
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        setChartError(err instanceof Error ? err.message : 'Failed to load chart data');
        setChartLoading(false);
      });

    return () => controller.abort();
  }, [chartEnabled, symbol, timeframe, activeIndicators, chartRefreshNonce]);

  // Fetch Similar Setups whenever symbol, timeframe, activeIndicators, or manual refresh changes
  useEffect(() => {
    if (!chartEnabled) return;
    const controller = new AbortController();
    setSimilarLoading(true);
    setSimilarError(null);

    api
      .findSimilar(
        {
          symbol,
          timeframe,
          active_indicators: activeIndicators,
          limit: 12,
        },
        controller.signal,
      )
      .then((res) => {
        setSimilarData(res);
        setSimilarLoading(false);
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        setSimilarError(err instanceof Error ? err.message : 'Failed to load similar setups');
        setSimilarLoading(false);
      });

    return () => controller.abort();
  }, [chartEnabled, symbol, timeframe, activeIndicators, similarRefreshNonce]);

  // Defer Feed ranking until user visits the Feed tab (avoids contending with initial Home chart)
  const feedEnabled = activeTab === 'for-you' || hasVisitedFeed;

  // Fetch Feed page 0 whenever filters or explicit refreshes change (keeping pinnedSymbol on TF switch)
  useEffect(() => {
    if (!feedEnabled) return;
    const controller = new AbortController();
    feedSessionRef.current += 1;
    const sessionId = feedSessionRef.current;
    feedLoadMoreLockRef.current = false;
    feedNextOffsetRef.current = 0;
    const pendingPin = pendingPinnedFeedRef.current;
    pendingPinnedFeedRef.current = null;

    setForYouLoading(true);
    setForYouLoadingMore(false);
    setForYouError(null);

    void (async () => {
      try {
        const res = await api.getForYou(
          forYouTimeframe,
          'all',
          FEED_PAGE_SIZE,
          0,
          controller.signal,
        );
        if (controller.signal.aborted || feedSessionRef.current !== sessionId) return;

        let finalItems = res.items;
        if (pendingPin?.symbol) {
          const existingIdx = finalItems.findIndex((i) => i.symbol === pendingPin.symbol);
          if (existingIdx >= 0) {
            const matched = finalItems[existingIdx];
            finalItems = [matched, ...finalItems.filter((_, idx) => idx !== existingIdx)];
          } else {
            const pinnedItem = await api.getFeedItem(
              pendingPin.symbol,
              forYouTimeframe,
              pendingPin.template,
              controller.signal,
            );
            if (controller.signal.aborted || feedSessionRef.current !== sessionId) return;
            if (pinnedItem) {
              finalItems = [
                pinnedItem,
                ...finalItems.filter((i) => i.symbol !== pinnedItem.symbol),
              ];
            }
          }
        }

        feedNextOffsetRef.current = res.items.length;
        setForYouData({
          ...res,
          items: finalItems,
        });
        setForYouDirty(false);
        setForYouLoading(false);
      } catch (err: unknown) {
        if (controller.signal.aborted || feedSessionRef.current !== sessionId) return;
        setForYouError(err instanceof Error ? err.message : 'Failed to load Feed');
        setForYouLoading(false);
      }
    })();

    return () => controller.abort();
  }, [feedEnabled, forYouTimeframe, forYouRefreshNonce]);

  const handleLoadMoreFeed = useCallback(() => {
    if (!forYouData || forYouLoading || feedLoadMoreLockRef.current) return;
    const totalEligible = forYouData.total_eligible ?? forYouData.items.length;
    const hasMore = forYouData.has_more ?? feedNextOffsetRef.current < totalEligible;
    if (!hasMore) return;

    const sessionId = feedSessionRef.current;
    const nextOffset = feedNextOffsetRef.current;
    feedLoadMoreLockRef.current = true;
    setForYouLoadingMore(true);

    api
      .getForYou(forYouTimeframe, 'all', FEED_PAGE_SIZE, nextOffset)
      .then((res) => {
        if (feedSessionRef.current !== sessionId) return;
        const advancedOffset = nextOffset + res.items.length;
        feedNextOffsetRef.current = advancedOffset;
        setForYouData((prev) => {
          if (!prev) return res;
          const seen = new Set(prev.items.map((item) => item.symbol));
          const merged = [...prev.items];
          for (const item of res.items) {
            if (!seen.has(item.symbol)) {
              seen.add(item.symbol);
              merged.push(item);
            }
          }
          const nextTotal = Math.max(res.total_eligible ?? merged.length, merged.length);
          const nextHasMore =
            res.items.length > 0 && (res.has_more ?? advancedOffset < nextTotal);
          return {
            ...prev,
            items: merged,
            offset: res.offset ?? nextOffset,
            total_eligible: nextTotal,
            has_more: nextHasMore,
            compute_ms: res.compute_ms,
          };
        });
      })
      .catch((err: unknown) => {
        if (feedSessionRef.current !== sessionId) return;
        const msg = err instanceof Error ? err.message : 'Failed to load more setups';
        pushToast(msg, 'error');
      })
      .finally(() => {
        if (feedSessionRef.current === sessionId) {
          feedLoadMoreLockRef.current = false;
          setForYouLoadingMore(false);
        }
      });
  }, [forYouData, forYouLoading, forYouTimeframe, pushToast]);

  const universeBySymbol = useMemo(() => {
    const map = new Map<string, UniverseItem>();
    for (const item of universe) {
      map.set(item.symbol, item);
    }
    return map;
  }, [universe]);

  const universeBySymbolRef = useRef(universeBySymbol);
  useEffect(() => {
    universeBySymbolRef.current = universeBySymbol;
  }, [universeBySymbol]);

  // Apply live cross-device Watchlist updates from Firestore without reloading chart/similar/feed
  useEffect(() => {
    if (watchlistRevision === 0 || !isCloudSessionActive()) return;
    const rawItems = getCachedCloudWatchlist();
    const metaMap = universeBySymbolRef.current;
    setWatchlist(
      rawItems.map((item) => {
        const meta = metaMap.get(item.symbol);
        if (!meta) return item;
        return {
          ...item,
          name: meta.name || item.name,
          sector: meta.sector || item.sector,
          asset_type: meta.asset_type || item.asset_type,
          last_close: meta.last_close,
          change_pct: meta.change_pct,
        };
      }),
    );
  }, [watchlistRevision]);

  const watchlistedSymbols = useMemo(
    () => new Set(watchlist.map((item) => item.symbol)),
    [watchlist],
  );

  const handleToggleIndicatorPreset = useCallback((preset: IndicatorConfig) => {
    setActiveLayoutId(null);
    setActiveIndicators((prev) => {
      const presetId = getCanonicalIndicatorId(preset);
      const exists = prev.some((i) => getCanonicalIndicatorId(i) === presetId);
      if (exists) {
        return prev.filter((i) => getCanonicalIndicatorId(i) !== presetId);
      }
      return [...prev, normalizeIndicator(preset, prev.length)];
    });
  }, []);

  const handleAddCustomIndicator = useCallback(
    (indicator: IndicatorConfig) => {
      setActiveLayoutId(null);
      const id = getCanonicalIndicatorId(indicator);
      setActiveIndicators((prev) => {
        if (prev.some((i) => getCanonicalIndicatorId(i) === id)) {
          pushToast(`${getIndicatorLabel(indicator)} is already active`, 'info');
          return prev;
        }
        return [...prev, normalizeIndicator(indicator, prev.length)];
      });
    },
    [pushToast],
  );

  const handleRemoveIndicator = useCallback((id: string) => {
    setActiveLayoutId(null);
    setActiveIndicators((prev) => prev.filter((i) => getCanonicalIndicatorId(i) !== id));
  }, []);

  const handleClearIndicators = useCallback(() => {
    setActiveLayoutId(null);
    setActiveIndicators([]);
  }, []);

  const handleToggleFeedIndicatorPreset = useCallback((preset: IndicatorConfig) => {
    setFeedIndicators((prev) => {
      const presetId = getCanonicalIndicatorId(preset);
      const exists = prev.some((i) => getCanonicalIndicatorId(i) === presetId);
      if (exists) {
        return prev.filter((i) => getCanonicalIndicatorId(i) !== presetId);
      }
      return [...prev, normalizeIndicator(preset, prev.length)];
    });
  }, []);

  const handleAddCustomFeedIndicator = useCallback(
    (indicator: IndicatorConfig) => {
      const id = getCanonicalIndicatorId(indicator);
      setFeedIndicators((prev) => {
        if (prev.some((i) => getCanonicalIndicatorId(i) === id)) {
          pushToast(`${getIndicatorLabel(indicator)} is already active on Feed`, 'info');
          return prev;
        }
        return [...prev, normalizeIndicator(indicator, prev.length)];
      });
    },
    [pushToast],
  );

  const handleApplyLayout = useCallback(
    (layout: ChartLayout) => {
      setActiveIndicators(layout.indicators.map((ind, idx) => normalizeIndicator(ind, idx)));
      setActiveLayoutId(layout.id);
      navigate({ timeframe: layout.timeframe }, 'replace');
      pushToast(`Applied layout "${layout.name}"`, 'success');
    },
    [navigate, pushToast],
  );

  const handleSaveLayout = useCallback(
    async (name: string) => {
      try {
        const created = await api.createLayout({
          name,
          timeframe,
          indicators: activeIndicators,
          chart_options: {},
        });
        setLayouts((prev) => [created, ...prev]);
        setActiveLayoutId(created.id);
        pushToast(`Saved layout "${created.name}"`, 'success');
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Could not save layout';
        pushToast(msg, 'error');
      }
    },
    [timeframe, activeIndicators, pushToast],
  );

  const handleDeleteLayout = useCallback(
    async (id: string) => {
      try {
        await api.deleteLayout(id);
        setLayouts((prev) => prev.filter((l) => l.id !== id));
        if (activeLayoutId === id) setActiveLayoutId(null);
        pushToast('Deleted layout', 'info');
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Could not delete layout';
        pushToast(msg, 'error');
      }
    },
    [activeLayoutId, pushToast],
  );

  const submitFeedback = useCallback(
    async (
      targetSymbol: string,
      targetTimeframe: Timeframe,
      action: FeedbackAction,
      indicatorsForSnapshot: IndicatorConfig[],
      windowEnd?: string | null,
      preserveFeedOrder = false,
      existingFeedback?: CurrentFeedback | null,
    ) => {
      const key = `${targetSymbol}:${targetTimeframe}`;
      const isToggleOff = Boolean(existingFeedback && existingFeedback.action === action);
      setPendingFeedbackKey(key);
      try {
        if (existingFeedback && existingFeedback.action === action) {
          const res = await api.deleteFeedback(existingFeedback.id);

          setChartData((prev) =>
            prev &&
            ((prev.symbol === targetSymbol && prev.timeframe === targetTimeframe) ||
              prev.current_feedback?.id === existingFeedback.id)
              ? { ...prev, current_feedback: null }
              : prev,
          );
          setSimilarData((prev) =>
            prev
              ? {
                  ...prev,
                  matches: prev.matches.map((m) =>
                    (m.symbol === targetSymbol && m.timeframe === targetTimeframe) ||
                    m.current_feedback?.id === existingFeedback.id
                      ? { ...m, current_feedback: null }
                      : m,
                  ),
                }
              : prev,
          );
          setForYouData((prev) =>
            prev
              ? {
                  ...prev,
                  taste_profile: res.taste_profile,
                  items: prev.items.map((item) =>
                    (item.symbol === targetSymbol && item.timeframe === targetTimeframe) ||
                    item.current_feedback?.id === existingFeedback.id
                      ? { ...item, current_feedback: null }
                      : item,
                  ),
                }
              : prev,
          );

          setSnapshots((prev) => prev.filter((s) => s.id !== existingFeedback.id));

          if (preserveFeedOrder || hasVisitedFeedRef.current) {
            setForYouDirty(true);
          } else {
            setForYouRefreshNonce((n) => n + 1);
          }
          return;
        }

        const res = await api.createFeedback({
          symbol: targetSymbol,
          timeframe: targetTimeframe,
          action,
          active_indicators: indicatorsForSnapshot,
          window_end: windowEnd ?? undefined,
        });

        const cf = {
          id: res.snapshot.id,
          action: res.snapshot.action,
          created_at: res.snapshot.created_at,
        };

        setChartData((prev) =>
          prev && prev.symbol === targetSymbol && prev.timeframe === targetTimeframe
            ? { ...prev, current_feedback: cf }
            : prev,
        );
        setSimilarData((prev) =>
          prev
            ? {
                ...prev,
                matches: prev.matches.map((m) =>
                  m.symbol === targetSymbol && m.timeframe === targetTimeframe
                    ? { ...m, current_feedback: cf }
                    : m,
                ),
              }
            : prev,
        );
        setForYouData((prev) =>
          prev
            ? {
                ...prev,
                taste_profile: res.taste_profile,
                items: prev.items.map((item) =>
                  item.symbol === targetSymbol && item.timeframe === targetTimeframe
                    ? { ...item, current_feedback: cf }
                    : item,
                ),
              }
            : prev,
        );

        setSnapshots((prev) => [res.snapshot, ...prev.filter((s) => s.id !== res.snapshot.id)]);

        if (preserveFeedOrder || hasVisitedFeedRef.current) {
          setForYouDirty(true);
        } else {
          setForYouRefreshNonce((n) => n + 1);
        }

        if (action === 'like') {
          promptAuthIfNeeded('like');
        }
      } catch (err) {
        const msg =
          err instanceof Error
            ? err.message
            : isToggleOff
              ? 'Failed to remove feedback snapshot'
              : 'Failed to save feedback snapshot';
        pushToast(msg, 'error');
      } finally {
        setPendingFeedbackKey(null);
      }
    },
    [pushToast, promptAuthIfNeeded],
  );

  const handleMainFeedback = useCallback(
    (action: FeedbackAction) => {
      void submitFeedback(
        symbol,
        timeframe,
        action,
        activeIndicators,
        chartData?.window_end ?? null,
        false,
        chartData?.current_feedback ?? null,
      );
    },
    [
      submitFeedback,
      symbol,
      timeframe,
      activeIndicators,
      chartData?.window_end,
      chartData?.current_feedback,
    ],
  );

  const handleSimilarFeedback = useCallback(
    (match: SimilarMatch, action: FeedbackAction) => {
      void submitFeedback(
        match.symbol,
        match.timeframe,
        action,
        activeIndicators,
        match.window_end,
        false,
        match.current_feedback,
      );
    },
    [submitFeedback, activeIndicators],
  );

  const handleForYouFeedback = useCallback(
    (item: ForYouItem, action: FeedbackAction) => {
      void submitFeedback(
        item.symbol,
        item.timeframe,
        action,
        feedIndicators,
        item.window_end,
        true,
        item.current_feedback,
      );
    },
    [submitFeedback, feedIndicators],
  );

  const handleToggleWatchlist = useCallback(
    async (item: WatchlistAddRequest) => {
      if (pendingWatchlistRef.current !== null) return;
      const targetSymbol = item.symbol;
      const alreadySaved = watchlistedSymbols.has(targetSymbol);
      pendingWatchlistRef.current = targetSymbol;
      setPendingWatchlistSymbol(targetSymbol);
      try {
        if (alreadySaved) {
          const res = await api.removeFromWatchlist(targetSymbol);
          setWatchlist((prev) =>
            prev.filter((entry) => entry.symbol !== targetSymbol && entry.symbol !== res.symbol),
          );
          pushToast(`Removed ${targetSymbol} from Watchlist`, 'info');
        } else {
          const added = await api.addToWatchlist(item);
          setWatchlist((prev) => [
            added,
            ...prev.filter(
              (entry) => entry.symbol !== added.symbol && entry.symbol !== targetSymbol,
            ),
          ]);
          pushToast(`Added ${added.symbol || targetSymbol} to Watchlist`, 'success');
          promptAuthIfNeeded('watchlist');
        }
      } catch (err) {
        const msg =
          err instanceof Error
            ? err.message
            : alreadySaved
              ? 'Could not remove from Watchlist'
              : 'Could not add to Watchlist';
        pushToast(msg, 'error');
      } finally {
        pendingWatchlistRef.current = null;
        setPendingWatchlistSymbol(null);
      }
    },
    [watchlistedSymbols, pushToast, promptAuthIfNeeded],
  );

  const handleRemoveFromWatchlist = useCallback(
    async (targetSymbol: string) => {
      if (pendingWatchlistRef.current !== null) return;
      pendingWatchlistRef.current = targetSymbol;
      setPendingWatchlistSymbol(targetSymbol);
      try {
        const res = await api.removeFromWatchlist(targetSymbol);
        setWatchlist((prev) =>
          prev.filter((entry) => entry.symbol !== targetSymbol && entry.symbol !== res.symbol),
        );
        pushToast(`Removed ${targetSymbol} from Watchlist`, 'info');
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Could not remove from Watchlist';
        pushToast(msg, 'error');
      } finally {
        pendingWatchlistRef.current = null;
        setPendingWatchlistSymbol(null);
      }
    },
    [pushToast],
  );

  const handleOpenFromForYou = useCallback(
    (item: ForYouItem) => {
      navigate({ tab: 'chart', symbol: item.symbol, timeframe: item.timeframe }, 'push');
    },
    [navigate],
  );

  const handleOpenFromWatchlist = useCallback(
    (item: WatchlistItem) => {
      navigate({ tab: 'chart', symbol: item.symbol, timeframe: item.timeframe }, 'push');
    },
    [navigate],
  );

  const handleSelectSimilarSymbol = useCallback(
    (nextSymbol: string) => {
      navigate({ symbol: nextSymbol }, 'push');
      if (
        typeof window !== 'undefined' &&
        typeof window.matchMedia === 'function' &&
        window.matchMedia('(max-width: 960px)').matches
      ) {
        const prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
        window.requestAnimationFrame(() => {
          window.scrollTo({
            top: 0,
            behavior: prefersReducedMotion ? 'auto' : 'smooth',
          });
        });
      }
    },
    [navigate],
  );

  const handleFeedTimeframeChange = useCallback(
    (nextTf: Timeframe, pinnedSymbol?: string | null, pinnedTemplate?: ForYouItem | null) => {
      pendingPinnedFeedRef.current = pinnedSymbol
        ? { symbol: pinnedSymbol, template: pinnedTemplate ?? null }
        : null;
      navigate({ feedTimeframe: nextTf }, 'replace');
    },
    [navigate],
  );

  const handleFeedViewChange = useCallback(
    (nextView: FeedViewMode) => {
      if (nextView === routeRef.current.feedView && routeRef.current.tab === 'for-you') {
        return;
      }
      navigate({ tab: 'for-you', feedView: nextView }, 'push');
    },
    [navigate],
  );

  const handleSyncBhavcopy = useCallback(async () => {
    setSyncingBhavcopy(true);
    try {
      const res = await api.refreshBhavcopy();
      pushToast(res.message || `Synced ${res.updated_symbols} symbols`, 'success');
      clearFundamentalsCache();
      const cacheClears: Promise<void>[] = [];
      if (hasVisitedFeedRef.current) {
        cacheClears.push(
          import('./components/FeedTradingViewChart').then((m) => {
            m.clearFeedMobileHistoryCache();
          }),
        );
      }
      if (hasVisitedWatchlistRef.current) {
        cacheClears.push(
          import('./components/WatchlistView').then((m) => {
            m.clearWatchlistCandlesCache();
          }),
        );
      }
      await Promise.all(cacheClears);
      fullUniverseLoadedRef.current = false;
      fullUniversePromiseRef.current = null;
      await loadInitialMetadata();
      ensureFullUniverse(true);
      setChartRefreshNonce((n) => n + 1);
      setSimilarRefreshNonce((n) => n + 1);
      setForYouRefreshNonce((n) => n + 1);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Bhavcopy sync failed';
      pushToast(msg, 'error');
    } finally {
      setSyncingBhavcopy(false);
    }
  }, [ensureFullUniverse, loadInitialMetadata, pushToast]);

  const handleTabKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    const order: ActiveTab[] = ['chart', 'for-you', 'watchlist'];
    const currentIdx = order.indexOf(activeTab);
    let nextIdx: number | null = null;
    if (e.key === 'ArrowRight') nextIdx = (currentIdx + 1) % order.length;
    else if (e.key === 'ArrowLeft') nextIdx = (currentIdx - 1 + order.length) % order.length;
    else if (e.key === 'Home') nextIdx = 0;
    else if (e.key === 'End') nextIdx = order.length - 1;

    if (nextIdx !== null) {
      e.preventDefault();
      const nextTab = order[nextIdx];
      navigate({ tab: nextTab }, 'push');
      tabRefs.current[nextTab]?.focus();
    }
  };

  const mainStats = chartData?.stats ?? null;
  const mainIsUp = (mainStats?.change_pct ?? 0) >= 0;
  const mainLiked = chartData?.current_feedback?.action === 'like';
  const mainDisliked = chartData?.current_feedback?.action === 'dislike';
  const mainFeedbackBusy = pendingFeedbackKey === `${symbol}:${timeframe}`;
  const mainSymbol = chartData?.symbol ?? symbol;
  const mainWatchlisted = watchlistedSymbols.has(mainSymbol);
  const mainWatchlistBusy = pendingWatchlistSymbol === mainSymbol;

  const handleMainWatchlistToggle = useCallback(() => {
    if (!chartData) return;
    void handleToggleWatchlist({
      symbol: mainSymbol,
      name: chartData.name,
      sector: chartData.sector,
      asset_type: chartData.asset_type,
      timeframe,
      last_close: chartData.stats.last_close,
      change_pct: chartData.stats.change_pct,
    });
  }, [chartData, mainSymbol, timeframe, handleToggleWatchlist]);

  const handleShareChart = useCallback(
    async (target: {
      symbol: string;
      timeframe: Timeframe;
      lastClose?: number | null;
      changePct?: number | null;
    }) => {
      try {
        const outcome = await shareChartSetup(target);
        if (outcome === 'copied') {
          pushToast(`Copied ${target.symbol} chart link`, 'success');
        }
      } catch {
        pushToast(`Could not share ${target.symbol} link`, 'error');
      }
    },
    [pushToast],
  );

  const handleMainShare = useCallback(() => {
    void handleShareChart({
      symbol: mainSymbol,
      timeframe,
      lastClose: mainStats?.last_close,
      changePct: mainStats?.change_pct,
    });
  }, [handleShareChart, mainSymbol, timeframe, mainStats?.last_close, mainStats?.change_pct]);

  const handleForYouShare = useCallback(
    (item: ForYouItem) => {
      void handleShareChart({
        symbol: item.symbol,
        timeframe: item.timeframe,
        lastClose: item.last_close,
        changePct: item.change_pct,
      });
    },
    [handleShareChart],
  );

  const showOnboarding = !guideDismissed && snapshots.length === 0;
  const nextThemeLabel = resolvedTheme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme';
  const feedTotalEligible = forYouData?.total_eligible ?? forYouData?.items.length ?? 0;
  const feedHasMore =
    forYouData?.has_more ?? (forYouData ? forYouData.items.length < feedTotalEligible : false);

  return (
    <div className={`app-shell${activeTab === 'for-you' ? ' is-feed-tab' : ''}`}>
      <a href="#workspace-main" className="skip-link visually-hidden">
        Skip to workspace
      </a>

      <header className="app-header">
        <div className="header-left">
          <button
            type="button"
            className="brand"
            onClick={() => navigate({ tab: 'chart' }, 'push')}
            aria-label="NiftyPulse chart workspace"
            title="Return to main chart workspace"
          >
            <BrandLogo />
          </button>

          <nav className="workspace-nav" aria-label="Workspace">
            <div
              className="workspace-tabs"
              role="tablist"
              aria-label="Workspace views"
              onKeyDown={handleTabKeyDown}
            >
              <button
                ref={(el) => {
                  tabRefs.current.chart = el;
                }}
                id="tab-chart"
                type="button"
                role="tab"
                className="workspace-tab"
                aria-selected={activeTab === 'chart'}
                tabIndex={activeTab === 'chart' ? 0 : -1}
                onClick={() => navigate({ tab: 'chart' }, 'push')}
              >
                <span className="workspace-tab-icon" aria-hidden="true">
                  <Home size={21} />
                </span>
                <span className="workspace-tab-label">Home</span>
              </button>

              <button
                ref={(el) => {
                  tabRefs.current['for-you'] = el;
                }}
                id="tab-for-you"
                type="button"
                role="tab"
                className="workspace-tab"
                aria-selected={activeTab === 'for-you'}
                tabIndex={activeTab === 'for-you' ? 0 : -1}
                onClick={() => navigate({ tab: 'for-you' }, 'push')}
              >
                <span className="workspace-tab-icon" aria-hidden="true">
                  <Compass size={21} />
                </span>
                <span className="workspace-tab-label">Feed</span>
              </button>

              <button
                ref={(el) => {
                  tabRefs.current.watchlist = el;
                }}
                id="tab-watchlist"
                type="button"
                role="tab"
                className="workspace-tab"
                aria-selected={activeTab === 'watchlist'}
                tabIndex={activeTab === 'watchlist' ? 0 : -1}
                onClick={() => navigate({ tab: 'watchlist' }, 'push')}
              >
                <span className="workspace-tab-icon" aria-hidden="true">
                  <Bookmark size={21} fill={activeTab === 'watchlist' ? 'currentColor' : 'none'} />
                  {watchlist.length > 0 && (
                    <span className="tab-count-mobile num">{watchlist.length}</span>
                  )}
                </span>
                <span className="workspace-tab-label">Watchlist</span>
                {watchlist.length > 0 && (
                  <span className="tab-count num" aria-hidden="true">
                    {watchlist.length}
                  </span>
                )}
              </button>
            </div>
          </nav>
        </div>

        <div className="header-right">
          <div className="header-right-desktop">
            <button
              type="button"
              className="search-trigger"
              onClick={() => setSearchOpen(true)}
              aria-label="Search NSE symbols and indices"
              title="Search Nifty 500 stocks and indices (shortcut: /)"
            >
              <Search size={15} aria-hidden="true" />
              <span className="search-trigger-label">Search NSE 500</span>
              <kbd className="kbd-hint">/</kbd>
            </button>

            <button
              type="button"
              className="btn-subtle"
              onClick={handleToggleTheme}
              aria-label={nextThemeLabel}
              title={nextThemeLabel}
            >
              {resolvedTheme === 'dark' ? (
                <Sun size={15} aria-hidden="true" />
              ) : (
                <Moon size={15} aria-hidden="true" />
              )}
              <span className="theme-label">{resolvedTheme === 'dark' ? 'Light' : 'Dark'}</span>
            </button>

            <div className="market-status">
              <div className="market-meta num">
                <span>
                  {health ? `${health.universe_size} symbols` : 'NSE Universe'}
                </span>
                {health?.latest_date && (
                  <>
                    <span className="meta-divider" aria-hidden="true">
                      ·
                    </span>
                    <span>{formatDateShort(health.latest_date)}</span>
                  </>
                )}
              </div>

              <button
                type="button"
                className="btn-subtle"
                onClick={() => void handleSyncBhavcopy()}
                disabled={syncingBhavcopy}
                aria-label="Sync Bhavcopy"
                title="Refresh daily end-of-day prices from NSE Bhavcopy"
              >
                {syncingBhavcopy ? (
                  <RefreshCw size={14} aria-hidden="true" />
                ) : (
                  <Database size={14} aria-hidden="true" />
                )}
                <span className="sync-label">{syncingBhavcopy ? 'Syncing' : 'Sync Bhavcopy'}</span>
              </button>
            </div>

            <AccountMenu
              snapshotCount={snapshots.length}
              watchlistCount={watchlist.length}
              layoutCount={layouts.length}
            />
          </div>

          <MobileHeaderMenu
            resolvedTheme={resolvedTheme}
            nextThemeLabel={nextThemeLabel}
            health={health}
            syncingBhavcopy={syncingBhavcopy}
            watchlistCount={watchlist.length}
            layoutCount={layouts.length}
            onOpenSearch={() => setSearchOpen(true)}
            onToggleTheme={handleToggleTheme}
            onSyncBhavcopy={() => void handleSyncBhavcopy()}
          />
        </div>
      </header>

      <main id="workspace-main" className="app-main" tabIndex={-1}>
        <div
          className="home-shell tab-panel"
          role="tabpanel"
          aria-labelledby="tab-chart"
          hidden={activeTab !== 'chart'}
        >
          {chartEnabled && (
            <>
              {showOnboarding && (
                <div className="onboarding-strip">
                  <p className="onboarding-copy">
                    <strong>Quick start:</strong>
                    <span>
                      Inspect a chart, compare Similar setups on the right, then click Like or
                      Dislike to train your personalized Feed.
                    </span>
                  </p>
                  <button
                    type="button"
                    className="pill-remove"
                    aria-label="Dismiss quick start hint"
                    title="Dismiss quick start hint"
                    onClick={dismissGuide}
                  >
                    <X size={15} aria-hidden="true" />
                  </button>
                </div>
              )}

              {/* Full-Width Single-Row Looping Index & ETF Strip */}
              <div className="index-marquee-bar" aria-label="Market indices and ETFs">
                <div className="index-marquee-viewport">
                  <div className="index-marquee-track">
                    {[0, 1].map((copyIdx) => (
                      <div
                        key={copyIdx}
                        className="index-marquee-group"
                        role={copyIdx === 0 ? 'group' : undefined}
                        aria-label={copyIdx === 0 ? 'Benchmark indices and ETFs' : undefined}
                        aria-hidden={copyIdx === 1 ? 'true' : undefined}
                      >
                        {QUICK_INDICES.map((idx) => {
                          const info = universeBySymbol.get(idx.symbol);
                          const isSelected = symbol === idx.symbol;
                          const up = (info?.change_pct ?? 0) >= 0;
                          return (
                            <button
                              key={`${copyIdx}-${idx.symbol}`}
                              type="button"
                              className={`index-chip${isSelected ? ' is-active' : ''}`}
                              aria-current={copyIdx === 0 && isSelected ? 'true' : undefined}
                              tabIndex={copyIdx === 1 ? -1 : undefined}
                              title={`Load ${idx.symbol} chart`}
                              onClick={() => navigate({ symbol: idx.symbol }, 'push')}
                            >
                              <span>{idx.shortLabel}</span>
                              <span
                                className={`index-chip-pct num${
                                  info ? (up ? ' text-bull' : ' text-bear') : ''
                                }`}
                                aria-hidden={info ? undefined : true}
                              >
                                {info ? formatPct(info.change_pct) : '\u00A0'}
                              </span>
                            </button>
                          );
                        })}
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              <div className="desk-layout">
              <section className="chart-column" aria-label="Interactive chart workspace">
                {/* Chart Header + Actions */}
                <div className="chart-header">
                  <div className="chart-header-top">
                    <div className="symbol-block">
                      <div className="symbol-title-row">
                        <h1 className="symbol-title">{chartData?.symbol ?? symbol}</h1>
                        {chartData?.asset_type === 'stock' && (
                          <StockLogo
                            symbol={chartData.symbol}
                            size="lg"
                            eager
                            className="chart-header-logo"
                          />
                        )}
                      </div>

                      {mainStats && (
                        <div className="price-readout">
                          <span className="price-value">{formatPrice(mainStats.last_close)}</span>
                          <span className={`price-change ${mainIsUp ? 'text-bull' : 'text-bear'}`}>
                            <span className="price-change-abs">
                              {mainStats.change >= 0 ? '+' : ''}
                              {mainStats.change.toFixed(2)} (
                            </span>
                            <span>{formatPct(mainStats.change_pct)}</span>
                            <span className="price-change-abs">)</span>
                          </span>
                        </div>
                      )}

                      {chartData && (
                        <span
                          className="symbol-meta"
                          title={`${chartData.name} · ${
                            chartData.asset_type === 'index' ? 'Benchmark index' : chartData.sector
                          }`}
                        >
                          {chartData.name} ·{' '}
                          {chartData.asset_type === 'index' ? 'Benchmark index' : chartData.sector}
                        </span>
                      )}
                    </div>

                    <div className="chart-actions">
                      <button
                        type="button"
                        className="watchlist-btn"
                        aria-pressed={mainWatchlisted}
                        aria-label={`Watchlist ${mainSymbol}`}
                        disabled={mainWatchlistBusy || !chartData}
                        onClick={handleMainWatchlistToggle}
                        title={
                          mainWatchlisted
                            ? `Remove ${mainSymbol} from Watchlist`
                            : `Add ${mainSymbol} to Watchlist`
                        }
                      >
                        <Bookmark
                          size={17}
                          strokeWidth={1.85}
                          aria-hidden="true"
                          fill={mainWatchlisted ? 'currentColor' : 'none'}
                        />
                        <span>{mainWatchlisted ? 'Watchlisted' : 'Watchlist'}</span>
                      </button>

                      <button
                        type="button"
                        className="feedback-btn like"
                        aria-pressed={mainLiked}
                        disabled={mainFeedbackBusy || !chartData}
                        onClick={() => handleMainFeedback('like')}
                        title={
                          mainLiked
                            ? 'Remove like from this setup'
                            : 'Save this chart pattern as a setup you like'
                        }
                      >
                        <ThumbsUp
                          size={15}
                          strokeWidth={1.85}
                          aria-hidden="true"
                          fill={mainLiked ? 'currentColor' : 'none'}
                        />
                        <span>{mainLiked ? 'Liked' : 'Like'}</span>
                      </button>

                      <button
                        type="button"
                        className="feedback-btn dislike"
                        aria-pressed={mainDisliked}
                        disabled={mainFeedbackBusy || !chartData}
                        onClick={() => handleMainFeedback('dislike')}
                        title={
                          mainDisliked
                            ? 'Remove dislike from this setup'
                            : 'Save this chart pattern as a setup to avoid'
                        }
                      >
                        <ThumbsDown
                          size={15}
                          strokeWidth={1.85}
                          aria-hidden="true"
                          fill={mainDisliked ? 'currentColor' : 'none'}
                        />
                        <span>{mainDisliked ? 'Disliked' : 'Dislike'}</span>
                      </button>

                      <button
                        type="button"
                        className="btn-subtle chart-share-btn"
                        aria-label={`Share ${mainSymbol} chart`}
                        title={`Share ${mainSymbol} chart link`}
                        disabled={!chartData}
                        onClick={handleMainShare}
                      >
                        <Send size={15} strokeWidth={1.85} aria-hidden="true" />
                      </button>
                    </div>
                  </div>

                  {/* Timeframe, Indicators, Layouts Toolbar */}
                  <div className="chart-toolbar">
                    <div className="toolbar-left">
                      <div className="segmented" role="group" aria-label="Chart timeframe">
                        {(['1H', '1D', '1W'] as const).map((tf) => (
                          <button
                            key={tf}
                            type="button"
                            className="segmented-item num"
                            aria-pressed={timeframe === tf}
                            title={`Switch chart and similar setups to ${tf} timeframe`}
                            onClick={() => {
                              setActiveLayoutId(null);
                              navigate({ timeframe: tf }, 'replace');
                            }}
                          >
                            {tf}
                          </button>
                        ))}
                      </div>

                      <IndicatorsPopover
                        activeIndicators={activeIndicators}
                        onTogglePreset={handleToggleIndicatorPreset}
                        onAddCustom={handleAddCustomIndicator}
                      />

                      <LayoutsControl
                        layouts={layouts}
                        activeLayoutId={activeLayoutId}
                        currentTimeframe={timeframe}
                        activeIndicators={activeIndicators}
                        onApplyLayout={handleApplyLayout}
                        onSaveLayout={handleSaveLayout}
                        onDeleteLayout={handleDeleteLayout}
                      />

                      <div className="segmented chart-zoom-group" role="group" aria-label="Chart zoom and view">
                        <button
                          type="button"
                          className="segmented-item chart-zoom-btn"
                          aria-label="Zoom out chart"
                          title="Zoom out chart (time and price)"
                          disabled={!chartData}
                          onClick={() => chartHandleRef.current?.zoomOut()}
                        >
                          <ZoomOut size={14} aria-hidden="true" />
                        </button>
                        <button
                          type="button"
                          className="segmented-item chart-zoom-btn"
                          aria-label="Zoom in chart"
                          title="Zoom in chart (time and price)"
                          disabled={!chartData}
                          onClick={() => chartHandleRef.current?.zoomIn()}
                        >
                          <ZoomIn size={14} aria-hidden="true" />
                        </button>
                        <button
                          type="button"
                          className="segmented-item chart-zoom-btn"
                          aria-label="Reset chart view"
                          title="Reset auto-fit view (or double-click chart)"
                          disabled={!chartData}
                          onClick={() => chartHandleRef.current?.resetView()}
                        >
                          <RotateCcw size={14} aria-hidden="true" />
                        </button>
                      </div>
                    </div>

                    {mainStats && mainStats.rel_volume > 0 && (
                      <div className="toolbar-stats">
                        <span>
                          Rel vol{' '}
                          <span className="toolbar-stat-val">
                            {mainStats.rel_volume.toFixed(2)}x
                          </span>
                        </span>
                      </div>
                    )}
                  </div>
                </div>

                {/* Active Indicators Legend Strip */}
                {activeIndicators.length > 0 && (
                  <div className="active-indicators-row" aria-label="Active indicators">
                    {activeIndicators.map((ind, idx) => {
                      const id = getCanonicalIndicatorId(ind);
                      const label = getIndicatorLabel(ind);
                      const color = getIndicatorColor(ind, idx);
                      return (
                        <span key={id} className="indicator-pill">
                          <span
                            className="indicator-swatch"
                            style={{ backgroundColor: color }}
                            aria-hidden="true"
                          />
                          <span className="num">{label}</span>
                          <button
                            type="button"
                            className="pill-remove"
                            aria-label={`Remove ${label}`}
                            title={`Remove ${label}`}
                            onClick={() => handleRemoveIndicator(id)}
                          >
                            <X size={13} aria-hidden="true" />
                          </button>
                        </span>
                      );
                    })}

                    <button
                      type="button"
                      className="clear-indicators-btn"
                      title="Remove all indicators and return to clean candlesticks"
                      onClick={handleClearIndicators}
                    >
                      Clear all
                    </button>
                  </div>
                )}

                {chartError && (
                  <div style={{ padding: '12px 20px' }}>
                    <div className="error-banner" role="alert">
                      <span>{chartError}</span>
                      <button
                        type="button"
                        className="btn-subtle"
                        onClick={() => setChartRefreshNonce((n) => n + 1)}
                      >
                        Retry
                      </button>
                    </div>
                  </div>
                )}

                {/* Hero TradingView Candlestick Chart */}
                <Suspense
                  fallback={
                    <div className="chart-stage" data-theme={resolvedTheme}>
                      <div className="tv-chart-host" aria-label="Loading interactive chart">
                        <div className="chart-loading-overlay">
                          <div
                            className="skeleton-chart"
                            style={{ inlineSize: '100%', blockSize: '100%' }}
                          />
                        </div>
                      </div>
                    </div>
                  }
                >
                  <TradingViewChart
                    ref={chartHandleRef}
                    symbol={chartData?.symbol ?? symbol}
                    timeframe={timeframe}
                    candles={chartData?.candles ?? []}
                    indicators={chartData?.indicators ?? []}
                    theme={resolvedTheme}
                    loading={chartLoading}
                    overlayActions={
                      <ChartCanvasActions
                        className="chart-stage-mobile-actions"
                        symbol={mainSymbol}
                        liked={mainLiked}
                        disliked={mainDisliked}
                        watchlisted={mainWatchlisted}
                        feedbackBusy={mainFeedbackBusy}
                        watchlistBusy={mainWatchlistBusy}
                        disabled={!chartData}
                        onLike={() => handleMainFeedback('like')}
                        onDislike={() => handleMainFeedback('dislike')}
                        onToggleWatchlist={handleMainWatchlistToggle}
                        onShare={handleMainShare}
                      />
                    }
                  />
                </Suspense>
              </section>

              {/* Right Rail: Similar Setups */}
              <div className="similar-rail-wrap">
                <Suspense
                  fallback={
                    <aside className="similar-rail" aria-label="Loading similar setups">
                      <div className="rail-header">
                        <div className="rail-title-row">
                          <h2 className="section-heading">Similar setups</h2>
                        </div>
                      </div>
                      <div className="similar-list">
                        {[0, 1, 2, 3].map((idx) => (
                          <div key={idx} className="skeleton-card">
                            <div className="skeleton-bar" style={{ inlineSize: '46%' }} />
                            <div className="skeleton-chart" />
                          </div>
                        ))}
                      </div>
                    </aside>
                  }
                >
                  <SimilarSetupsPanel
                    querySymbol={symbol}
                    data={similarData}
                    loading={similarLoading}
                    error={similarError}
                    theme={resolvedTheme}
                    onRefresh={() => setSimilarRefreshNonce((n) => n + 1)}
                    onSelectSymbol={handleSelectSimilarSymbol}
                    onFeedback={handleSimilarFeedback}
                    pendingFeedbackKey={pendingFeedbackKey}
                  />
                </Suspense>
              </div>
            </div>
            </>
          )}
        </div>

        <div
          className="feed-tabpanel tab-panel"
          role="tabpanel"
          aria-labelledby="tab-for-you"
          hidden={activeTab !== 'for-you'}
        >
          {(activeTab === 'for-you' || hasVisitedFeed) && (
            <Suspense
              fallback={
                <div className="page-container feed-page">
                  <div className="view-header">
                    <div className="view-title-block">
                      <h1 className="view-title">Feed</h1>
                    </div>
                  </div>
                  <div className="card-grid" role="progressbar" aria-label="Loading Feed">
                    {[0, 1, 2].map((idx) => (
                      <div key={idx} className="feed-card">
                        <div className="skeleton-bar" style={{ inlineSize: '52%' }} />
                        <div className="skeleton-chart" style={{ blockSize: '160px' }} />
                        <div className="skeleton-bar" style={{ inlineSize: '68%' }} />
                      </div>
                    ))}
                  </div>
                </div>
              }
            >
              <ForYouView
                isActive={activeTab === 'for-you'}
                data={forYouData}
                universeBySymbol={universeBySymbol}
                onEnsureUniverse={ensureFullUniverse}
                loading={forYouLoading}
                loadingMore={forYouLoadingMore}
                hasMore={feedHasMore}
                totalEligible={feedTotalEligible}
                dirty={forYouDirty}
                error={forYouError}
                timeframe={forYouTimeframe}
                feedView={feedView}
                activeIndicators={feedIndicators}
                theme={resolvedTheme}
                onChangeTimeframe={handleFeedTimeframeChange}
                onFeedViewChange={handleFeedViewChange}
                onToggleIndicatorPreset={handleToggleFeedIndicatorPreset}
                onAddCustomIndicator={handleAddCustomFeedIndicator}
                onRefresh={() => setForYouRefreshNonce((n) => n + 1)}
                onLoadMore={handleLoadMoreFeed}
                onOpenAndFindSimilar={handleOpenFromForYou}
                onFeedback={handleForYouFeedback}
                pendingFeedbackKey={pendingFeedbackKey}
                watchlistedSymbols={watchlistedSymbols}
                pendingWatchlistSymbol={pendingWatchlistSymbol}
                onToggleWatchlist={handleToggleWatchlist}
                onShare={handleForYouShare}
              />
            </Suspense>
          )}
        </div>

        <div
          className="tab-panel"
          role="tabpanel"
          aria-labelledby="tab-watchlist"
          hidden={activeTab !== 'watchlist'}
        >
          {(activeTab === 'watchlist' || hasVisitedWatchlist) && (
            <Suspense
              fallback={
                <div className="page-container">
                  <div className="view-header">
                    <div className="view-title-block">
                      <h1 className="view-title">Watchlist</h1>
                    </div>
                  </div>
                  <div className="card-grid" role="progressbar" aria-label="Loading watchlist">
                    {[0, 1, 2].map((idx) => (
                      <div key={idx} className="feed-card">
                        <div className="skeleton-bar" style={{ inlineSize: '48%' }} />
                        <div className="skeleton-chart" style={{ blockSize: '104px' }} />
                        <div className="skeleton-bar" style={{ inlineSize: '64%' }} />
                      </div>
                    ))}
                  </div>
                </div>
              }
            >
              <WatchlistView
                isActive={activeTab === 'watchlist'}
                items={watchlist}
                loading={watchlistLoading}
                universeBySymbol={universeBySymbol}
                theme={resolvedTheme}
                pendingWatchlistSymbol={pendingWatchlistSymbol}
                onRemoveSymbol={handleRemoveFromWatchlist}
                onOpenChart={handleOpenFromWatchlist}
                onGoToFeed={() => navigate({ tab: 'for-you' }, 'push')}
                onGoToChart={() => navigate({ tab: 'chart' }, 'push')}
              />
            </Suspense>
          )}
        </div>
      </main>

      {searchOpen && (
        <Suspense fallback={null}>
          <SymbolSearchDialog
            open={searchOpen}
            onClose={() => setSearchOpen(false)}
            universe={universe}
            activeSymbol={symbol}
            onSelectSymbol={(nextSymbol) => {
              navigate({ tab: 'chart', symbol: nextSymbol }, 'push');
            }}
          />
        </Suspense>
      )}

      {authModalOpen && (
        <Suspense fallback={null}>
          <AuthModal theme={resolvedTheme} />
        </Suspense>
      )}

      {/* Centralized polite live region for feedback & layout toasts */}
      <div className="toast-region" aria-live="polite" aria-atomic="true">
        {toasts.map((toast) => (
          <div key={toast.id} className={`toast-item ${toast.tone}`}>
            <span>{toast.text}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

export default App;
