import { useCallback, useEffect, useMemo, useRef, useState, type SyntheticEvent } from 'react';
import {
  ArrowUpRight,
  Bookmark,
  ChevronLeft,
  ChevronRight,
  ChevronsUp,
  Compass,
  Maximize2,
  RefreshCw,
  Send,
  ThumbsDown,
  ThumbsUp,
} from 'lucide-react';
import type {
  FeedbackAction,
  ForYouItem,
  ForYouResponse,
  IndicatorConfig,
  Timeframe,
  UniverseItem,
  WatchlistAddRequest,
} from '../types/api';
import type { FeedViewMode } from '../lib/historyRoute';
import type { ResolvedTheme } from '../lib/theme';
import {
  format52wProximity,
  formatAsOfDate,
  formatPct,
  formatPrice,
  formatScore,
} from '../lib/format';
import { useFundamentals } from '../lib/useFundamentals';
import { prefetchStockLogos } from '../lib/useStockLogos';
import { ChartCanvasActions } from './ChartCanvasActions';
import { FeedTradingViewChart, DesktopFeedChartSlot } from './FeedTradingViewChart';
import { FeedViewTabs } from './FeedViewTabs';
import { FundamentalCardBody } from './FundamentalCardBody';
import { FundamentalSheetDialog } from './FundamentalSheetDialog';
import { FundamentalStockRail } from './FundamentalStockRail';
import { IndicatorsPopover } from './IndicatorsPopover';
import { StockLogo } from './StockLogo';

interface ForYouViewProps {
  isActive: boolean;
  data: ForYouResponse | null;
  universeBySymbol?: ReadonlyMap<string, UniverseItem>;
  loading: boolean;
  loadingMore: boolean;
  hasMore: boolean;
  totalEligible: number;
  dirty: boolean;
  error: string | null;
  timeframe: Timeframe;
  feedView?: FeedViewMode;
  activeIndicators: IndicatorConfig[];
  theme: ResolvedTheme;
  onChangeTimeframe: (
    tf: Timeframe,
    pinnedSymbol?: string | null,
    pinnedTemplate?: ForYouItem | null,
  ) => void;
  onFeedViewChange?: (view: FeedViewMode) => void;
  onToggleIndicatorPreset: (preset: IndicatorConfig) => void;
  onAddCustomIndicator: (indicator: IndicatorConfig) => void;
  onRefresh: () => void;
  onLoadMore: () => void;
  onOpenAndFindSimilar: (item: ForYouItem) => void;
  onFeedback: (item: ForYouItem, action: FeedbackAction) => void;
  pendingFeedbackKey: string | null;
  watchlistedSymbols: ReadonlySet<string>;
  pendingWatchlistSymbol: string | null;
  onToggleWatchlist: (item: WatchlistAddRequest) => void;
  onShare: (item: ForYouItem) => void;
}

const SWIPE_HINT_START_DELAY_MS = 1000;
const SWIPE_HINT_SCROLL_ARM_MS = 180;

function toWatchlistPayload(item: ForYouItem): WatchlistAddRequest {
  return {
    symbol: item.symbol,
    name: item.name,
    sector: item.sector,
    asset_type: item.asset_type,
    timeframe: item.timeframe,
    last_close: item.last_close,
    change_pct: item.change_pct,
  };
}

function useIsMobileFeed(): boolean {
  const [isMobile, setIsMobile] = useState<boolean>(() =>
    typeof window !== 'undefined' ? window.matchMedia('(max-width: 768px)').matches : false,
  );

  useEffect(() => {
    const mq = window.matchMedia('(max-width: 768px)');
    const onChange = (e: MediaQueryListEvent) => setIsMobile(e.matches);
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);

  return isMobile;
}

function stopMobileGesture(e: SyntheticEvent): void {
  e.stopPropagation();
}

export function ForYouView({
  isActive,
  data,
  universeBySymbol,
  loading,
  loadingMore,
  hasMore,
  totalEligible,
  dirty,
  error,
  timeframe,
  feedView,
  activeIndicators,
  theme,
  onChangeTimeframe,
  onFeedViewChange,
  onToggleIndicatorPreset,
  onAddCustomIndicator,
  onRefresh,
  onLoadMore,
  onOpenAndFindSimilar,
  onFeedback,
  pendingFeedbackKey,
  watchlistedSymbols,
  pendingWatchlistSymbol,
  onToggleWatchlist,
  onShare,
}: ForYouViewProps) {
  const isMobile = useIsMobileFeed();

  const [uncontrolledFeedView, setUncontrolledFeedView] = useState<FeedViewMode>('technical');
  const activeFeedView: FeedViewMode = feedView ?? uncontrolledFeedView;
  const isFundamentalView = activeFeedView === 'fundamental';

  // Mobile vertical snap feed state
  const [activeSlideIndex, setActiveSlideIndex] = useState(0);
  // Fundamental "Read more" native dialog item (shared across desktop and mobile)
  const [detailItem, setDetailItem] = useState<ForYouItem | null>(null);
  const effectiveDetailItem = isActive && isFundamentalView ? detailItem : null;

  const {
    bySymbol: fundamentalsBySymbol,
    financialsBySymbol,
    loading: fundamentalsLoading,
    financialsLoading,
    error: fundamentalsError,
    lastSync: fundamentalsLastSync,
    retry: retryFundamentals,
  } = useFundamentals(isActive && isFundamentalView);

  useEffect(() => {
    if (isActive) {
      prefetchStockLogos();
    }
  }, [isActive]);

  const desktopGridRef = useRef<HTMLDivElement | null>(null);
  const desktopReportRef = useRef<HTMLElement | null>(null);
  const desktopSentinelRef = useRef<HTMLDivElement | null>(null);
  const mobileShellRef = useRef<HTMLDivElement | null>(null);
  const mobileScrollerRef = useRef<HTMLDivElement | null>(null);
  const nudgeTargetRef = useRef<HTMLDivElement | null>(null);
  const scrollRafRef = useRef<number | null>(null);
  const autoAdvanceTimerRef = useRef<number | null>(null);
  const savedMobileScrollTopRef = useRef<number>(0);
  const playedSwipeHintForVisitRef = useRef<boolean>(false);
  const cancelSwipeHintRef = useRef<(() => void) | null>(null);
  const pendingDesktopAnchorRef = useRef<{ symbol: string; top: number } | null>(null);
  const prevFeedViewRef = useRef<FeedViewMode>(activeFeedView);
  const suppressMobileScrollSyncRef = useRef<boolean>(false);
  const pendingAdvanceRef = useRef<boolean>(false);

  const loadedItems = useMemo(() => data?.items ?? [], [data]);
  const effectiveTotal = Math.max(totalEligible, loadedItems.length);

  const fundamentalsAsOf = useMemo(() => {
    if (!isFundamentalView) return null;
    for (const item of loadedItems) {
      const rec = fundamentalsBySymbol[item.symbol];
      if (rec?.price_adjusted_date) {
        const formatted = formatAsOfDate(rec.price_adjusted_date);
        if (formatted) return formatted;
      }
    }
    return formatAsOfDate(fundamentalsLastSync);
  }, [isFundamentalView, loadedItems, fundamentalsBySymbol, fundamentalsLastSync]);

  const safeSlideIdx =
    loadedItems.length > 0 ? Math.min(activeSlideIndex, loadedItems.length - 1) : 0;
  const activeFundamentalItem = loadedItems[safeSlideIdx] ?? null;

  const safeSlideIdxRef = useRef(safeSlideIdx);
  useEffect(() => {
    safeSlideIdxRef.current = safeSlideIdx;
  }, [safeSlideIdx]);

  const scrollFundamentalReportToTop = useCallback(() => {
    if (isMobile) {
      savedMobileScrollTopRef.current = 0;
      mobileScrollerRef.current?.scrollTo({ top: 0, behavior: 'auto' });
      return;
    }
    const reportEl = desktopReportRef.current;
    if (reportEl) {
      const top = Math.max(0, reportEl.getBoundingClientRect().top + window.scrollY - 84);
      if (window.scrollY > top) {
        window.scrollTo({ top, behavior: 'auto' });
      }
    }
  }, [isMobile]);

  // Complete a queued "Next" step once the next page of stocks finishes loading
  const prevLoadedCountRef = useRef(loadedItems.length);
  const prevLoadingMoreRef = useRef(loadingMore);
  useEffect(() => {
    const prevCount = prevLoadedCountRef.current;
    const wasLoadingMore = prevLoadingMoreRef.current;
    prevLoadedCountRef.current = loadedItems.length;
    prevLoadingMoreRef.current = loadingMore;

    if (!pendingAdvanceRef.current) return;

    if (loadedItems.length > prevCount) {
      pendingAdvanceRef.current = false;
      const nextIdx = Math.min(loadedItems.length - 1, safeSlideIdxRef.current + 1);
      setDetailItem(null);
      setActiveSlideIndex(nextIdx);
      scrollFundamentalReportToTop();
    } else if ((wasLoadingMore && !loadingMore) || (!loadingMore && !hasMore)) {
      pendingAdvanceRef.current = false;
    }
  }, [loadedItems.length, loadingMore, hasMore, scrollFundamentalReportToTop]);

  // Restore exact mobile scroll position when Feed tab becomes active again
  const wasActiveRef = useRef(isActive);
  useEffect(() => {
    const becameActive = isActive && !wasActiveRef.current;
    wasActiveRef.current = isActive;
    if (!becameActive || !isMobile) return;
    const rafId = requestAnimationFrame(() => {
      const scroller = mobileScrollerRef.current;
      if (!scroller) return;
      if (isFundamentalView) {
        if (Math.abs(scroller.scrollTop - savedMobileScrollTopRef.current) > 1) {
          scroller.scrollTo({ top: savedMobileScrollTopRef.current, behavior: 'auto' });
        }
        return;
      }
      const slides = scroller.querySelectorAll<HTMLElement>('.feed-snap-slide');
      const targetTop =
        slides[safeSlideIdxRef.current]?.offsetTop ?? savedMobileScrollTopRef.current;
      if (Math.abs(scroller.scrollTop - targetTop) > 1) {
        scroller.scrollTo({ top: targetTop, behavior: 'auto' });
      }
    });
    return () => cancelAnimationFrame(rafId);
  }, [isActive, isMobile, isFundamentalView]);

  // Desktop Technical Tab infinite scroll observer (Fundamental Tab uses left rail observer)
  useEffect(() => {
    if (!isActive || isMobile || isFundamentalView) return;
    const node = desktopSentinelRef.current;
    if (!node) return;
    if (!hasMore || loadingMore || loading) return;

    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) {
          onLoadMore();
        }
      },
      { rootMargin: '440px 0px' },
    );

    observer.observe(node);
    return () => observer.disconnect();
  }, [
    isActive,
    isMobile,
    isFundamentalView,
    hasMore,
    loadingMore,
    loading,
    onLoadMore,
    loadedItems.length,
  ]);

  // Auto-prefetch whenever active index approaches within 5 stocks of loaded items
  useEffect(() => {
    if (!isActive) return;
    if (!isMobile && !isFundamentalView) return;
    if (!hasMore || loadingMore || loading) return;
    if (loadedItems.length === 0) return;
    if (safeSlideIdx >= loadedItems.length - 5) {
      onLoadMore();
    }
  }, [
    isActive,
    isMobile,
    isFundamentalView,
    safeSlideIdx,
    loadedItems.length,
    hasMore,
    loadingMore,
    loading,
    onLoadMore,
  ]);

  const clearAutoAdvance = () => {
    if (autoAdvanceTimerRef.current !== null) {
      window.clearTimeout(autoAdvanceTimerRef.current);
      autoAdvanceTimerRef.current = null;
    }
  };

  useEffect(() => {
    return () => {
      if (scrollRafRef.current !== null) {
        cancelAnimationFrame(scrollRafRef.current);
      }
      if (autoAdvanceTimerRef.current !== null) {
        window.clearTimeout(autoAdvanceTimerRef.current);
        autoAdvanceTimerRef.current = null;
      }
    };
  }, []);

  const hasNextMobileSlide = loadedItems.length > safeSlideIdx + 1;

  // Every-visit 2.4s Instagram Reels / YouTube Shorts style upward drag-peek swipe gesture on mobile Technical Feed
  useEffect(() => {
    if (!isActive) {
      playedSwipeHintForVisitRef.current = false;
      cancelSwipeHintRef.current?.();
      return;
    }
    if (!isMobile || isFundamentalView || !hasNextMobileSlide) return;
    if (playedSwipeHintForVisitRef.current) return;
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;

    const shell = mobileShellRef.current;
    const scroller = mobileScrollerRef.current;
    const target = nudgeTargetRef.current;
    if (!shell || !scroller || !target) return;

    playedSwipeHintForVisitRef.current = true;

    let cancelled = false;
    let activeAnim: Animation | null = null;
    let timerId: number | null = null;
    let scrollArmTimerId: number | null = null;
    let scrollAttached = false;

    const cleanupVisuals = () => {
      delete target.dataset.nudgeActive;
      delete shell.dataset.swipeHint;
    };

    const stopHint = () => {
      cancelled = true;
      if (timerId !== null) {
        window.clearTimeout(timerId);
        timerId = null;
      }
      if (scrollArmTimerId !== null) {
        window.clearTimeout(scrollArmTimerId);
        scrollArmTimerId = null;
      }
      if (activeAnim) {
        activeAnim.cancel();
        activeAnim = null;
      }
      if (scrollAttached) {
        scroller.removeEventListener('scroll', onUserInteract);
        scrollAttached = false;
      }
      cleanupVisuals();
      cancelSwipeHintRef.current = null;
    };

    const onUserInteract = () => stopHint();
    cancelSwipeHintRef.current = stopHint;

    scroller.addEventListener('touchstart', onUserInteract, { passive: true, once: true });
    scroller.addEventListener('pointerdown', onUserInteract, { passive: true, once: true });
    scroller.addEventListener('wheel', onUserInteract, { passive: true, once: true });

    scrollArmTimerId = window.setTimeout(() => {
      scrollArmTimerId = null;
      if (cancelled || scrollAttached) return;
      scroller.addEventListener('scroll', onUserInteract, { passive: true, once: true });
      scrollAttached = true;
    }, SWIPE_HINT_SCROLL_ARM_MS);

    timerId = window.setTimeout(() => {
      timerId = null;
      if (cancelled) return;

      if (!scrollAttached) {
        scroller.addEventListener('scroll', onUserInteract, { passive: true, once: true });
        scrollAttached = true;
      }

      target.dataset.nudgeActive = 'true';
      shell.dataset.swipeHint = 'true';

      if (typeof target.animate === 'function') {
        activeAnim = target.animate(
          [
            {
              transform: 'translateY(0px)',
              offset: 0,
              easing: 'cubic-bezier(0.22, 1, 0.36, 1)',
            },
            {
              transform: 'translateY(-84px)',
              offset: 0.24,
              easing: 'ease-in-out',
            },
            {
              transform: 'translateY(-90px)',
              offset: 0.48,
              easing: 'ease-in-out',
            },
            {
              transform: 'translateY(-84px)',
              offset: 0.72,
              easing: 'cubic-bezier(0.22, 1, 0.36, 1)',
            },
            {
              transform: 'translateY(0px)',
              offset: 1,
            },
          ],
          { duration: 2400, fill: 'none' },
        );
        const onDone = () => {
          activeAnim = null;
          if (scrollAttached) {
            scroller.removeEventListener('scroll', onUserInteract);
            scrollAttached = false;
          }
          cleanupVisuals();
          cancelSwipeHintRef.current = null;
        };
        activeAnim.onfinish = onDone;
        activeAnim.oncancel = onDone;
      } else {
        cleanupVisuals();
      }
    }, SWIPE_HINT_START_DELAY_MS);

    return () => {
      scroller.removeEventListener('touchstart', onUserInteract);
      scroller.removeEventListener('pointerdown', onUserInteract);
      scroller.removeEventListener('wheel', onUserInteract);
      stopHint();
    };
  }, [isActive, isMobile, isFundamentalView, hasNextMobileSlide]);

  const resetMobileScroll = () => {
    cancelSwipeHintRef.current?.();
    clearAutoAdvance();
    savedMobileScrollTopRef.current = 0;
    setActiveSlideIndex(0);
    mobileScrollerRef.current?.scrollTo({ top: 0, behavior: 'auto' });
  };

  const handleMobileFeedback = (item: ForYouItem, action: FeedbackAction, idx: number) => {
    cancelSwipeHintRef.current?.();
    clearAutoAdvance();
    const isToggleOff = item.current_feedback?.action === action;
    onFeedback(item, action);

    if (isToggleOff || isFundamentalView) {
      return;
    }

    if (idx + 1 >= loadedItems.length - 5 && hasMore && !loadingMore && !loading) {
      onLoadMore();
    }

    autoAdvanceTimerRef.current = window.setTimeout(() => {
      autoAdvanceTimerRef.current = null;
      const scroller = mobileScrollerRef.current;
      if (!scroller) return;

      const slides = scroller.querySelectorAll<HTMLElement>('.feed-snap-slide');
      const currentSlide = slides[idx];
      const nextSlide = slides[idx + 1];
      if (!nextSlide) return;

      const slideHeight = currentSlide?.clientHeight || scroller.clientHeight;
      const currentTop = currentSlide ? currentSlide.offsetTop : idx * scroller.clientHeight;
      if (slideHeight > 0 && Math.abs(scroller.scrollTop - currentTop) >= slideHeight * 0.45) {
        return;
      }

      const prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      const targetTop = nextSlide.offsetTop || (idx + 1) * scroller.clientHeight;
      scroller.scrollTo({
        top: targetTop,
        behavior: prefersReducedMotion ? 'auto' : 'smooth',
      });
    }, 280);
  };

  const findDesktopPinnedItem = (): ForYouItem | null => {
    if (loadedItems.length === 0) return null;
    const grid = desktopGridRef.current;
    if (!grid) return loadedItems[0];
    const cards = Array.from(grid.querySelectorAll<HTMLElement>('.feed-card[data-symbol]'));
    let bestSymbol: string | null = null;
    let bestScore = Infinity;
    for (const card of cards) {
      const rect = card.getBoundingClientRect();
      if (rect.bottom <= 84 || rect.top >= window.innerHeight) continue;
      const dist = Math.abs(rect.top - 88);
      if (dist < bestScore) {
        bestScore = dist;
        bestSymbol = card.dataset.symbol ?? null;
      }
    }
    if (bestSymbol) {
      const match = loadedItems.find((item) => item.symbol === bestSymbol);
      if (match) return match;
    }
    return loadedItems[0];
  };

  // Preserve active stock & scroll alignment across Technical <-> Fundamental switches
  useEffect(() => {
    const viewChanged = prevFeedViewRef.current !== activeFeedView;
    prevFeedViewRef.current = activeFeedView;
    if (!viewChanged || !isActive) return;

    if (isMobile) {
      suppressMobileScrollSyncRef.current = true;
      let releaseRafId: number | null = null;
      const snapRafId = requestAnimationFrame(() => {
        const scroller = mobileScrollerRef.current;
        if (scroller) {
          if (activeFeedView === 'fundamental') {
            scroller.scrollTo({ top: 0, behavior: 'auto' });
            savedMobileScrollTopRef.current = 0;
          } else {
            const slides = scroller.querySelectorAll<HTMLElement>('.feed-snap-slide');
            const targetTop = slides[safeSlideIdxRef.current]?.offsetTop ?? 0;
            if (Math.abs(scroller.scrollTop - targetTop) > 1) {
              scroller.scrollTo({ top: targetTop, behavior: 'auto' });
            }
            savedMobileScrollTopRef.current = scroller.scrollTop;
          }
        }
        releaseRafId = requestAnimationFrame(() => {
          suppressMobileScrollSyncRef.current = false;
        });
      });
      return () => {
        cancelAnimationFrame(snapRafId);
        if (releaseRafId !== null) {
          cancelAnimationFrame(releaseRafId);
        }
        suppressMobileScrollSyncRef.current = false;
      };
    }

    if (activeFeedView === 'fundamental') {
      pendingDesktopAnchorRef.current = null;
      const rafId = requestAnimationFrame(() => {
        if (window.scrollY > 40) {
          window.scrollTo({ top: 0, behavior: 'auto' });
        }
      });
      return () => cancelAnimationFrame(rafId);
    }

    const anchor = pendingDesktopAnchorRef.current;
    pendingDesktopAnchorRef.current = null;
    if (!anchor) return;

    const rafId = requestAnimationFrame(() => {
      const grid = desktopGridRef.current;
      if (!grid) return;
      const cards = Array.from(grid.querySelectorAll<HTMLElement>('.feed-card[data-symbol]'));
      const match = cards.find((el) => el.dataset.symbol === anchor.symbol);
      if (!match) return;
      const delta = match.getBoundingClientRect().top - anchor.top;
      if (Math.abs(delta) > 1) {
        window.scrollBy({ top: delta, behavior: 'auto' });
      }
    });
    return () => cancelAnimationFrame(rafId);
  }, [activeFeedView, isActive, isMobile]);

  const selectFundamentalIndex = useCallback(
    (nextIdx: number) => {
      if (loadedItems.length === 0) return;
      pendingAdvanceRef.current = false;
      const clamped = Math.max(0, Math.min(loadedItems.length - 1, nextIdx));
      setDetailItem(null);
      setActiveSlideIndex(clamped);

      if (clamped >= loadedItems.length - 5 && hasMore && !loadingMore && !loading) {
        onLoadMore();
      }

      scrollFundamentalReportToTop();
    },
    [loadedItems.length, hasMore, loadingMore, loading, onLoadMore, scrollFundamentalReportToTop],
  );

  const handleFundamentalNext = useCallback(() => {
    if (safeSlideIdx + 1 < loadedItems.length) {
      selectFundamentalIndex(safeSlideIdx + 1);
      return;
    }
    if (hasMore && !loadingMore && !loading) {
      pendingAdvanceRef.current = true;
      onLoadMore();
    }
  }, [safeSlideIdx, loadedItems.length, selectFundamentalIndex, hasMore, loadingMore, loading, onLoadMore]);

  const handleTimeframeChange = (nextTf: Timeframe) => {
    if (nextTf === timeframe) return;
    const pinnedItem = isMobile
      ? (loadedItems[safeSlideIdx] ?? null)
      : isFundamentalView
        ? (loadedItems[safeSlideIdx] ?? null)
        : findDesktopPinnedItem();
    if (isMobile) {
      resetMobileScroll();
    } else if (window.scrollY > 420) {
      const gridTop = desktopGridRef.current
        ? Math.max(0, desktopGridRef.current.getBoundingClientRect().top + window.scrollY - 88)
        : 0;
      window.scrollTo({ top: gridTop, behavior: 'auto' });
    }
    onChangeTimeframe(nextTf, pinnedItem?.symbol ?? null, pinnedItem);
  };

  const handleFeedViewChange = (nextView: FeedViewMode) => {
    if (nextView === activeFeedView) return;
    setDetailItem(null);
    pendingAdvanceRef.current = false;

    if (isMobile) {
      cancelSwipeHintRef.current?.();
      clearAutoAdvance();
      suppressMobileScrollSyncRef.current = true;
    } else if (nextView === 'fundamental') {
      // Sync the currently visible Technical card into the single-stock Fundamental view
      const pinned = window.scrollY >= 40 ? findDesktopPinnedItem() : (loadedItems[0] ?? null);
      if (pinned) {
        const pinnedIdx = loadedItems.findIndex((item) => item.symbol === pinned.symbol);
        if (pinnedIdx >= 0) {
          setActiveSlideIndex(pinnedIdx);
        }
      }
      pendingDesktopAnchorRef.current = null;
    } else {
      // Returning from Fundamental to Technical: scroll cleanly to the active stock's chart card
      const current = loadedItems[safeSlideIdx] ?? null;
      pendingDesktopAnchorRef.current = current ? { symbol: current.symbol, top: 88 } : null;
    }

    if (onFeedViewChange) {
      onFeedViewChange(nextView);
    } else {
      setUncontrolledFeedView(nextView);
    }
  };

  const handleRefreshClick = () => {
    pendingAdvanceRef.current = false;
    resetMobileScroll();
    onRefresh();
  };

  const handleMobileScroll = () => {
    if (!isActive || suppressMobileScrollSyncRef.current) return;
    if (scrollRafRef.current !== null) return;
    scrollRafRef.current = requestAnimationFrame(() => {
      scrollRafRef.current = null;
      const scroller = mobileScrollerRef.current;
      if (!scroller) return;
      savedMobileScrollTopRef.current = scroller.scrollTop;

      // Single-stock Fundamental view never switches stocks via vertical scroll
      if (isFundamentalView) return;

      const slideHeight = scroller.clientHeight;
      if (slideHeight <= 0) return;
      const nextIdx = Math.max(
        0,
        Math.min(loadedItems.length - 1, Math.round(scroller.scrollTop / slideHeight)),
      );
      setActiveSlideIndex(nextIdx);
      if (nextIdx >= loadedItems.length - 5 && hasMore && !loadingMore && !loading) {
        onLoadMore();
      }
    });
  };

  const detailMeta = effectiveDetailItem
    ? universeBySymbol?.get(effectiveDetailItem.symbol)
    : undefined;

  const detailDialog = (
    <FundamentalSheetDialog
      open={effectiveDetailItem !== null}
      onClose={() => setDetailItem(null)}
      symbol={effectiveDetailItem?.symbol ?? ''}
      name={effectiveDetailItem?.name ?? ''}
      sector={effectiveDetailItem?.sector ?? ''}
      lastClose={effectiveDetailItem?.last_close ?? null}
      changePct={effectiveDetailItem?.change_pct ?? null}
      high52w={detailMeta?.high_52w ?? null}
      low52w={detailMeta?.low_52w ?? null}
      near52wHighPct={effectiveDetailItem?.near_52w_high_pct ?? null}
      record={effectiveDetailItem ? fundamentalsBySymbol[effectiveDetailItem.symbol] : null}
      statements={effectiveDetailItem ? financialsBySymbol[effectiveDetailItem.symbol] : null}
      loading={fundamentalsLoading}
      statementsLoading={financialsLoading}
      onOpenChart={
        effectiveDetailItem
          ? () => {
              const target = effectiveDetailItem;
              setDetailItem(null);
              onOpenAndFindSimilar(target);
            }
          : undefined
      }
    />
  );

  // -------------------------------------------------------------------------
  // Mobile View (<= 768px): Full-Bleed Vertical Snap Feed (Technical / Fundamental)
  // -------------------------------------------------------------------------
  if (isMobile) {
    const displayTotal = effectiveTotal;
    const activeTabId = isFundamentalView ? 'feed-tab-fundamental' : 'feed-tab-technical';

    return (
      <div ref={mobileShellRef} className="feed-mobile-shell" aria-label="Feed">
        <h1 className="visually-hidden">Feed</h1>

        <div className={`feed-mobile-topbar${isFundamentalView ? ' is-fundamental' : ''}`}>
          <div className="feed-mobile-topbar-row">
            <FeedViewTabs
              value={activeFeedView}
              onChange={handleFeedViewChange}
              compact
              onInteract={() => cancelSwipeHintRef.current?.()}
            />

            <div className="feed-mobile-topbar-right">
              {isFundamentalView && dirty && (
                <button
                  type="button"
                  className="btn-subtle feed-mobile-refresh-btn is-active"
                  onClick={handleRefreshClick}
                  disabled={loading}
                  aria-label="Refresh feed order"
                  title="Refresh feed order"
                >
                  <RefreshCw size={14} aria-hidden="true" />
                </button>
              )}

              <span className="feed-mobile-counter num" aria-live="polite">
                {loadedItems.length > 0
                  ? `${safeSlideIdx + 1} / ${displayTotal}`
                  : `0 / ${displayTotal}`}
              </span>
            </div>
          </div>

          {!isFundamentalView && (
            <div className="feed-mobile-topbar-controls">
              <div className="segmented" role="group" aria-label="Feed timeframe">
                {(['1H', '1D', '1W'] as const).map((tf) => (
                  <button
                    key={tf}
                    type="button"
                    className="segmented-item num"
                    aria-pressed={timeframe === tf}
                    onClick={() => handleTimeframeChange(tf)}
                  >
                    {tf}
                  </button>
                ))}
              </div>

              <div className="feed-mobile-topbar-right">
                {dirty && (
                  <button
                    type="button"
                    className="btn-subtle feed-mobile-refresh-btn is-active"
                    onClick={handleRefreshClick}
                    disabled={loading}
                    aria-label="Refresh feed order"
                    title="Refresh feed order"
                  >
                    <RefreshCw size={14} aria-hidden="true" />
                  </button>
                )}

                <IndicatorsPopover
                  activeIndicators={activeIndicators}
                  onTogglePreset={onToggleIndicatorPreset}
                  onAddCustom={onAddCustomIndicator}
                  subtitle="Overlays on Feed charts"
                  compact
                  onTriggerClick={() => cancelSwipeHintRef.current?.()}
                />
              </div>
            </div>
          )}
        </div>

        <div
          className="feed-view-tabpanel"
          role="tabpanel"
          aria-labelledby={activeTabId}
        >
          {error && (
            <div style={{ padding: '10px' }}>
              <div className="error-banner" role="alert">
                <span>{error}</span>
                <button type="button" className="btn-subtle" onClick={handleRefreshClick}>
                  Retry
                </button>
              </div>
            </div>
          )}

          {isFundamentalView && fundamentalsError && (
            <div style={{ padding: '10px' }}>
              <div className="error-banner" role="alert">
                <span>{fundamentalsError}</span>
                <button type="button" className="btn-subtle" onClick={retryFundamentals}>
                  Retry
                </button>
              </div>
            </div>
          )}

          {loading && loadedItems.length === 0 ? (
            isFundamentalView ? (
              <div
                className="feed-snap-scroller is-fundamental"
                role="progressbar"
                aria-label="Loading Fundamentals"
              >
                <div className="feed-mobile-fund-content">
                  <div className="skeleton-bar" style={{ inlineSize: '42%', blockSize: '18px' }} />
                  <div className="skeleton-bar" style={{ inlineSize: '88%' }} />
                  <div className="skeleton-chart" style={{ blockSize: '160px' }} />
                </div>
              </div>
            ) : (
              <div className="feed-snap-scroller" role="progressbar" aria-label="Loading Feed">
                <div className="feed-snap-inner">
                  <div className="feed-snap-slide">
                    <div className="mobile-tv-stage is-placeholder" data-theme={theme}>
                      <div className="skeleton-chart" style={{ flex: 1, borderRadius: 0 }} />
                    </div>
                  </div>
                </div>
              </div>
            )
          ) : loadedItems.length === 0 ? (
            <div className="feed-mobile-empty">
              <h2 className="section-heading">No setups available</h2>
              <p>Refresh to browse ranked Nifty 500 setups.</p>
              <button type="button" className="btn-subtle" onClick={handleRefreshClick}>
                Refresh feed
              </button>
            </div>
          ) : isFundamentalView && activeFundamentalItem ? (
            (() => {
              const item = activeFundamentalItem;
              const liked = item.current_feedback?.action === 'like';
              const disliked = item.current_feedback?.action === 'dislike';
              const busy = pendingFeedbackKey === `${item.symbol}:${item.timeframe}`;
              const watchlisted = watchlistedSymbols.has(item.symbol);
              const watchlistBusy = pendingWatchlistSymbol === item.symbol;
              const isUp = item.change_pct >= 0;
              const prevItem = safeSlideIdx > 0 ? loadedItems[safeSlideIdx - 1] : null;
              const nextItem =
                safeSlideIdx + 1 < loadedItems.length ? loadedItems[safeSlideIdx + 1] : null;

              return (
                <div
                  ref={mobileScrollerRef}
                  className="feed-snap-scroller is-fundamental"
                  onScroll={handleMobileScroll}
                  aria-label={`${item.symbol} fundamentals`}
                >
                  <section
                    key={`${item.symbol}-${item.timeframe}-${item.window_end}`}
                    className="feed-mobile-fund-single"
                    data-symbol={item.symbol}
                    aria-label={`${item.symbol} fundamentals ${safeSlideIdx + 1} of ${displayTotal}`}
                  >
                    <div className="fund-mobile-sticky-wrap">
                      <div className="feed-mobile-fund-header is-sticky">
                        <div className="feed-mobile-fund-identity">
                          <span className="feed-mobile-fund-symbol-row">
                            <span className="feed-mobile-fund-symbol">{item.symbol}</span>
                            {item.asset_type === 'stock' && (
                              <StockLogo symbol={item.symbol} size="md" eager />
                            )}
                          </span>
                          <span className="feed-mobile-fund-name">{item.name}</span>
                        </div>

                        <div className="feed-mobile-fund-right">
                          <div className="feed-mobile-fund-price">
                            <span
                              className="mono"
                              style={{ fontSize: 'var(--text-body)', fontWeight: 600 }}
                            >
                              {formatPrice(item.last_close)}
                            </span>
                            <span
                              className={`mono ${isUp ? 'text-bull' : 'text-bear'}`}
                              style={{ fontSize: 'var(--text-sm)' }}
                            >
                              {formatPct(item.change_pct)}
                            </span>
                          </div>

                          <button
                            type="button"
                            className="feed-mobile-fund-open-btn"
                            aria-label={`Open full ${item.symbol} chart`}
                            title={`Open full ${item.symbol} chart`}
                            onPointerDown={stopMobileGesture}
                            onTouchStart={stopMobileGesture}
                            onDoubleClick={stopMobileGesture}
                            onClick={(e) => {
                              e.stopPropagation();
                              cancelSwipeHintRef.current?.();
                              onOpenAndFindSimilar(item);
                            }}
                          >
                            <Maximize2 size={14} aria-hidden="true" />
                          </button>
                        </div>
                      </div>
                    </div>

                    <div className="feed-mobile-fund-content">
                      <FundamentalCardBody
                        symbol={item.symbol}
                        name={item.name}
                        sector={item.sector}
                        record={fundamentalsBySymbol[item.symbol]}
                        statements={financialsBySymbol[item.symbol]}
                        loading={fundamentalsLoading}
                        statementsLoading={financialsLoading}
                        compact
                        onOpenDetail={() => setDetailItem(item)}
                        onInteract={() => cancelSwipeHintRef.current?.()}
                      />

                      <div className="feed-mobile-fund-footer">
                        <ChartCanvasActions
                          className="is-docked"
                          symbol={item.symbol}
                          liked={liked}
                          disliked={disliked}
                          watchlisted={watchlisted}
                          feedbackBusy={busy}
                          watchlistBusy={watchlistBusy}
                          onLike={() => handleMobileFeedback(item, 'like', safeSlideIdx)}
                          onDislike={() => handleMobileFeedback(item, 'dislike', safeSlideIdx)}
                          onToggleWatchlist={() => {
                            cancelSwipeHintRef.current?.();
                            onToggleWatchlist(toWatchlistPayload(item));
                          }}
                          onShare={() => {
                            cancelSwipeHintRef.current?.();
                            onShare(item);
                          }}
                        />
                      </div>

                      <nav
                        className="fund-stock-pager is-mobile"
                        aria-label="Switch stock"
                      >
                        <button
                          type="button"
                          className="btn-subtle fund-pager-btn"
                          disabled={!prevItem}
                          aria-label={
                            prevItem ? `Previous stock: ${prevItem.symbol}` : 'No previous stock'
                          }
                          onClick={() => selectFundamentalIndex(safeSlideIdx - 1)}
                        >
                          <ChevronLeft size={15} aria-hidden="true" />
                          <span className="fund-pager-label">
                            {prevItem ? prevItem.symbol : 'Prev'}
                          </span>
                        </button>

                        <span className="fund-pager-status num">
                          {safeSlideIdx + 1} / {displayTotal}
                        </span>

                        <button
                          type="button"
                          className="btn-subtle fund-pager-btn"
                          disabled={!nextItem && (!hasMore || loadingMore)}
                          aria-label={
                            nextItem
                              ? `Next stock: ${nextItem.symbol}`
                              : hasMore
                                ? 'Load next stock'
                                : 'No next stock'
                          }
                          onClick={handleFundamentalNext}
                        >
                          <span className="fund-pager-label">
                            {nextItem ? nextItem.symbol : loadingMore ? 'Loading...' : 'Next'}
                          </span>
                          <ChevronRight size={15} aria-hidden="true" />
                        </button>
                      </nav>

                      <div className="fund-switch-technical-wrap">
                        <button
                          type="button"
                          className="fund-switch-technical-btn"
                          onClick={() => handleFeedViewChange('technical')}
                        >
                          Browse stocks in Technical tab
                        </button>
                      </div>
                    </div>
                  </section>
                </div>
              );
            })()
          ) : (
            <div
              ref={mobileScrollerRef}
              className="feed-snap-scroller"
              onScroll={handleMobileScroll}
              aria-label="Ranked setups feed"
            >
              <div ref={nudgeTargetRef} className="feed-snap-inner">
                {loadedItems.map((item, idx) => {
                  const liked = item.current_feedback?.action === 'like';
                  const disliked = item.current_feedback?.action === 'dislike';
                  const busy = pendingFeedbackKey === `${item.symbol}:${item.timeframe}`;
                  const watchlisted = watchlistedSymbols.has(item.symbol);
                  const watchlistBusy = pendingWatchlistSymbol === item.symbol;
                  const shouldMountChart =
                    isActive && Math.abs(idx - safeSlideIdx) <= 1;
                  const isUp = item.change_pct >= 0;
                  const sectorTag = (
                    item.asset_type === 'index' ? 'INDICES' : item.sector || 'NSE'
                  ).toUpperCase();

                  return (
                    <section
                      key={`${item.symbol}-${item.timeframe}-${item.window_end}`}
                      className="feed-snap-slide"
                      data-symbol={item.symbol}
                      aria-label={`${item.symbol} setup ${idx + 1} of ${displayTotal}`}
                    >
                      {shouldMountChart ? (
                        <FeedTradingViewChart
                          variant="mobile"
                          symbol={item.symbol}
                          timeframe={item.timeframe}
                          sector={item.sector}
                          assetType={item.asset_type}
                          lastClose={item.last_close}
                          changePct={item.change_pct}
                          candles={item.mini_candles}
                          activeIndicators={activeIndicators}
                          theme={theme}
                          onOpenChart={() => onOpenAndFindSimilar(item)}
                          onDoubleTapLike={() => {
                            if (!liked) {
                              handleMobileFeedback(item, 'like', idx);
                            }
                          }}
                          overlayActions={
                            <ChartCanvasActions
                              symbol={item.symbol}
                              liked={liked}
                              disliked={disliked}
                              watchlisted={watchlisted}
                              feedbackBusy={busy}
                              watchlistBusy={watchlistBusy}
                              onLike={() => handleMobileFeedback(item, 'like', idx)}
                              onDislike={() => handleMobileFeedback(item, 'dislike', idx)}
                              onToggleWatchlist={() => {
                                cancelSwipeHintRef.current?.();
                                onToggleWatchlist(toWatchlistPayload(item));
                              }}
                              onShare={() => {
                                cancelSwipeHintRef.current?.();
                                onShare(item);
                              }}
                            />
                          }
                        />
                      ) : (
                        <div className="mobile-tv-stage is-placeholder" data-theme={theme}>
                          <div className="mobile-tv-corner">
                            <div className="mobile-tv-symbol-line">
                              <span>
                                {item.symbol} · {item.timeframe} · {sectorTag}
                              </span>
                            </div>
                            <div
                              className={`mobile-tv-price-line num ${isUp ? 'is-bull' : 'is-bear'}`}
                            >
                              <span>{formatPrice(item.last_close)}</span>
                              <span>({formatPct(item.change_pct)})</span>
                            </div>
                          </div>
                        </div>
                      )}
                    </section>
                  );
                })}

                {loadingMore && (
                  <div className="feed-snap-slide" aria-live="polite">
                    <div className="mobile-tv-stage is-placeholder" data-theme={theme}>
                      <p className="text-muted">Loading next setups...</p>
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>

        {detailDialog}

        {/* Minimal animated upward double-chevron swipe indicator active only during the 2.4s drag-peek */}
        <div className="feed-swipe-cue" aria-hidden="true">
          <span className="feed-swipe-cue-pill">
            <ChevronsUp size={20} />
          </span>
        </div>
      </div>
    );
  }

  // -------------------------------------------------------------------------
  // Desktop View (>= 769px): Spacious Visual-First Ranked Feed (Technical / Fundamental)
  // -------------------------------------------------------------------------
  const desktopActiveTabId = isFundamentalView ? 'feed-tab-fundamental' : 'feed-tab-technical';

  return (
    <div className="page-container feed-page">
      <div className="view-header">
        <div className="view-title-block">
          <h1 className="view-title">Feed</h1>
          <p className="view-subtitle">
            Full-universe Nifty 500 stocks ranked by your saved visual structure preferences and
            active exploration probes.
          </p>
        </div>

        <div className="view-controls">
          <FeedViewTabs value={activeFeedView} onChange={handleFeedViewChange} />

          {!isFundamentalView && (
            <>
              <span className="feed-controls-divider" aria-hidden="true" />

              <div className="segmented" role="group" aria-label="Feed timeframe">
                {(['1H', '1D', '1W'] as const).map((tf) => (
                  <button
                    key={tf}
                    type="button"
                    className="segmented-item num"
                    aria-pressed={timeframe === tf}
                    onClick={() => handleTimeframeChange(tf)}
                  >
                    {tf}
                  </button>
                ))}
              </div>

              <IndicatorsPopover
                activeIndicators={activeIndicators}
                onTogglePreset={onToggleIndicatorPreset}
                onAddCustom={onAddCustomIndicator}
                subtitle="Overlays on Feed charts"
              />
            </>
          )}

          <button
            type="button"
            className="btn-subtle"
            onClick={handleRefreshClick}
            disabled={loading}
            title="Recompute personalized Feed rankings across Nifty 500"
          >
            <RefreshCw size={14} aria-hidden="true" />
            <span>{loading ? 'Updating' : 'Refresh'}</span>
          </button>
        </div>
      </div>

      <div
        className="feed-view-tabpanel"
        role="tabpanel"
        aria-labelledby={desktopActiveTabId}
      >
        {data && (
          <div className="feed-status-bar">
            <span className="num">
              {isFundamentalView
                ? `Stock ${loadedItems.length > 0 ? safeSlideIdx + 1 : 0} of ${effectiveTotal}`
                : `Showing ${loadedItems.length} of ${effectiveTotal} stocks`}
            </span>

            {dirty && (
              <div className="feed-dirty-banner">
                <span>Order updated from your latest rating</span>
                <button
                  type="button"
                  className="btn-subtle"
                  onClick={handleRefreshClick}
                  disabled={loading}
                >
                  <RefreshCw size={13} aria-hidden="true" />
                  <span>Refresh feed</span>
                </button>
              </div>
            )}

            {isFundamentalView && fundamentalsAsOf && (
              <span className="feed-status-meta num">
                Fundamentals as of {fundamentalsAsOf}
              </span>
            )}
          </div>
        )}

        {error && (
          <div className="error-banner" role="alert">
            <span>{error}</span>
            <button type="button" className="btn-subtle" onClick={handleRefreshClick}>
              Retry
            </button>
          </div>
        )}

        {isFundamentalView && fundamentalsError && (
          <div className="error-banner" role="alert">
            <span>{fundamentalsError}</span>
            <button type="button" className="btn-subtle" onClick={retryFundamentals}>
              Retry
            </button>
          </div>
        )}

        {loading && loadedItems.length === 0 && (
          isFundamentalView ? (
            <div
              className="fund-workspace"
              role="progressbar"
              aria-label="Loading Fundamental workspace"
            >
              <div className="fund-stock-rail" aria-hidden="true">
                <div className="fund-rail-header">
                  <div className="skeleton-bar" style={{ inlineSize: '52%' }} />
                </div>
                <div style={{ padding: '12px', display: 'flex', flexDirection: 'column', gap: '12px' }}>
                  {[0, 1, 2, 3, 4, 5].map((idx) => (
                    <div key={idx} className="skeleton-bar" style={{ inlineSize: `${72 + (idx % 3) * 8}%`, blockSize: '28px' }} />
                  ))}
                </div>
              </div>
              <div className="feed-card is-fundamental is-single-stock" aria-hidden="true">
                <div className="skeleton-bar" style={{ inlineSize: '36%', blockSize: '20px' }} />
                <div className="skeleton-bar" style={{ inlineSize: '84%' }} />
                <div className="skeleton-chart" style={{ blockSize: '220px' }} />
              </div>
            </div>
          ) : (
            <div className="card-grid feed-grid" role="progressbar" aria-label="Loading Feed setups">
              {[0, 1, 2, 3, 4, 5].map((idx) => (
                <div key={idx} className="feed-card">
                  <div className="skeleton-bar" style={{ inlineSize: '55%' }} />
                  <div className="skeleton-chart" style={{ blockSize: '224px' }} />
                  <div className="skeleton-bar" style={{ inlineSize: '82%' }} />
                  <div className="skeleton-bar" style={{ inlineSize: '44%' }} />
                </div>
              ))}
            </div>
          )
        )}

        {!loading && data && loadedItems.length === 0 && (
          <div className="empty-state">
            <h2 className="section-heading">No setups available</h2>
            <p>Refresh or load more setups to browse available Nifty 500 charts.</p>
            <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
              <button
                type="button"
                className="btn-subtle"
                onClick={handleRefreshClick}
                disabled={loading}
              >
                Refresh feed
              </button>
              {hasMore && (
                <button
                  type="button"
                  className="btn-subtle"
                  onClick={onLoadMore}
                  disabled={loadingMore}
                >
                  Load more setups
                </button>
              )}
            </div>
          </div>
        )}

        {loadedItems.length > 0 &&
          (isFundamentalView && activeFundamentalItem ? (
            (() => {
              const item = activeFundamentalItem;
              const isUp = item.change_pct >= 0;
              const isExplore = item.recommendation_type === 'explore';
              const isCold = item.recommendation_type === 'cold_start';
              const liked = item.current_feedback?.action === 'like';
              const disliked = item.current_feedback?.action === 'dislike';
              const busy = pendingFeedbackKey === `${item.symbol}:${item.timeframe}`;
              const watchlisted = watchlistedSymbols.has(item.symbol);
              const watchlistBusy = pendingWatchlistSymbol === item.symbol;
              const prevItem = safeSlideIdx > 0 ? loadedItems[safeSlideIdx - 1] : null;
              const nextItem =
                safeSlideIdx + 1 < loadedItems.length ? loadedItems[safeSlideIdx + 1] : null;

              return (
                <div className="fund-workspace">
                  <FundamentalStockRail
                    items={loadedItems}
                    activeIndex={safeSlideIdx}
                    totalEligible={effectiveTotal}
                    hasMore={hasMore}
                    loadingMore={loadingMore}
                    watchlistedSymbols={watchlistedSymbols}
                    onSelectIndex={selectFundamentalIndex}
                    onLoadMore={onLoadMore}
                  />

                  <article
                    ref={desktopReportRef}
                    key={`${item.symbol}-${item.timeframe}-${item.window_end}`}
                    className={`feed-card is-fundamental is-single-stock${
                      isExplore ? ' is-explore' : ''
                    }`}
                    data-symbol={item.symbol}
                    aria-label={`${item.symbol} fundamental report`}
                  >
                    <div className="feed-card-signal">
                      {isExplore ? (
                        <span
                          className="signal-explore"
                          style={{ display: 'inline-flex', alignItems: 'flex-start', gap: '6px' }}
                        >
                          <Compass
                            size={14}
                            aria-hidden="true"
                            style={{ flexShrink: 0, marginBlockStart: '3px' }}
                          />
                          <span>
                            Exploring:{' '}
                            {(item.probe_hypothesis ?? 'Testing structural factor').replace(
                              /^Exploring:\s*/i,
                              '',
                            )}
                          </span>
                        </span>
                      ) : isCold ? (
                        <span className="signal-cold">
                          {item.cluster_label ?? 'Nifty 500 archetype'}
                        </span>
                      ) : (
                        <span className="signal-exploit">
                          {item.cluster_label ?? 'Matches liked style'}
                        </span>
                      )}

                      <span className="num text-muted" style={{ flexShrink: 0, fontWeight: 600 }}>
                        {formatScore(item.affinity_score)}
                      </span>
                    </div>

                    <div className="fund-detail-sticky-wrap">
                      <div className="feed-card-header fund-detail-header">
                        <button
                          type="button"
                          className="setup-open-btn"
                          title={`Open ${item.symbol} chart and find similar setups`}
                          onClick={() => onOpenAndFindSimilar(item)}
                        >
                          <span className="setup-symbol-row">
                            <span className="setup-symbol is-report">{item.symbol}</span>
                            {item.asset_type === 'stock' && (
                              <StockLogo symbol={item.symbol} size="md" eager />
                            )}
                          </span>
                          <span className="setup-sector">{item.name}</span>
                        </button>

                        <div className="fund-detail-header-right">
                          <div className="setup-price-block">
                            <span className="mono fund-detail-price">
                              {formatPrice(item.last_close)}
                            </span>
                            <span
                              className={`mono ${isUp ? 'text-bull' : 'text-bear'}`}
                              style={{ fontSize: 'var(--text-sm)' }}
                            >
                              {formatPct(item.change_pct)}
                            </span>
                          </div>

                          <div className="setup-actions fund-detail-actions">
                            <button
                              type="button"
                              className="feedback-btn like"
                              aria-pressed={liked}
                              aria-label={`Like ${item.symbol}`}
                              title={`Like ${item.symbol} setup`}
                              disabled={busy}
                              onClick={() => onFeedback(item, 'like')}
                            >
                              <ThumbsUp
                                size={14}
                                strokeWidth={1.85}
                                aria-hidden="true"
                                fill={liked ? 'currentColor' : 'none'}
                              />
                              <span>{liked ? 'Liked' : 'Like'}</span>
                            </button>
                            <button
                              type="button"
                              className="feedback-btn dislike"
                              aria-pressed={disliked}
                              aria-label={`Dislike ${item.symbol}`}
                              title={`Dislike ${item.symbol} setup`}
                              disabled={busy}
                              onClick={() => onFeedback(item, 'dislike')}
                            >
                              <ThumbsDown
                                size={14}
                                strokeWidth={1.85}
                                aria-hidden="true"
                                fill={disliked ? 'currentColor' : 'none'}
                              />
                              <span>{disliked ? 'Disliked' : 'Dislike'}</span>
                            </button>
                            <button
                              type="button"
                              className="watchlist-btn compact"
                              aria-pressed={watchlisted}
                              aria-label={`Watchlist ${item.symbol}`}
                              title={
                                watchlisted
                                  ? `Remove ${item.symbol} from Watchlist`
                                  : `Add ${item.symbol} to Watchlist`
                              }
                              disabled={watchlistBusy}
                              onClick={() => onToggleWatchlist(toWatchlistPayload(item))}
                            >
                              <Bookmark
                                size={17}
                                strokeWidth={1.85}
                                aria-hidden="true"
                                fill={watchlisted ? 'currentColor' : 'none'}
                              />
                            </button>
                            <button
                              type="button"
                              className="btn-subtle feed-share-btn"
                              aria-label={`Share ${item.symbol} chart`}
                              title={`Share ${item.symbol} chart link`}
                              onClick={() => onShare(item)}
                            >
                              <Send size={15} strokeWidth={1.85} aria-hidden="true" />
                            </button>
                            <button
                              type="button"
                              className="btn-subtle"
                              title={`Open ${item.symbol} in the Chart workspace`}
                              onClick={() => onOpenAndFindSimilar(item)}
                            >
                              <span>Open chart</span>
                              <ArrowUpRight size={14} aria-hidden="true" />
                            </button>
                          </div>
                        </div>
                      </div>
                    </div>

                    <FundamentalCardBody
                      symbol={item.symbol}
                      name={item.name}
                      sector={item.sector}
                      record={fundamentalsBySymbol[item.symbol]}
                      statements={financialsBySymbol[item.symbol]}
                      loading={fundamentalsLoading}
                      statementsLoading={financialsLoading}
                      onOpenDetail={() => setDetailItem(item)}
                    />

                    <nav className="fund-stock-pager" aria-label="Switch stock">
                      <button
                        type="button"
                        className="btn-subtle fund-pager-btn"
                        disabled={!prevItem}
                        aria-label={
                          prevItem ? `Previous stock: ${prevItem.symbol}` : 'No previous stock'
                        }
                        onClick={() => selectFundamentalIndex(safeSlideIdx - 1)}
                      >
                        <ChevronLeft size={15} aria-hidden="true" />
                        <span className="fund-pager-label">
                          {prevItem ? `Prev: ${prevItem.symbol}` : 'Prev'}
                        </span>
                      </button>

                      <span className="fund-pager-status num">
                        {safeSlideIdx + 1} / {effectiveTotal}
                      </span>

                      <button
                        type="button"
                        className="btn-subtle fund-pager-btn"
                        disabled={!nextItem && (!hasMore || loadingMore)}
                        aria-label={
                          nextItem ? `Next stock: ${nextItem.symbol}` : 'Load next stock'
                        }
                        onClick={handleFundamentalNext}
                      >
                        <span className="fund-pager-label">
                          {nextItem
                            ? `Next: ${nextItem.symbol}`
                            : loadingMore
                              ? 'Loading...'
                              : 'Next'}
                        </span>
                        <ChevronRight size={15} aria-hidden="true" />
                      </button>
                    </nav>
                  </article>
                </div>
              );
            })()
          ) : (
            <div ref={desktopGridRef} className="card-grid feed-grid">
              {loadedItems.map((item, idx) => {
                const isUp = item.change_pct >= 0;
                const isExplore = item.recommendation_type === 'explore';
                const isCold = item.recommendation_type === 'cold_start';
                const liked = item.current_feedback?.action === 'like';
                const disliked = item.current_feedback?.action === 'dislike';
                const busy = pendingFeedbackKey === `${item.symbol}:${item.timeframe}`;
                const watchlisted = watchlistedSymbols.has(item.symbol);
                const watchlistBusy = pendingWatchlistSymbol === item.symbol;

                return (
                  <article
                    key={`${item.symbol}-${item.timeframe}-${item.window_end}`}
                    className={`feed-card${isExplore ? ' is-explore' : ''}`}
                    data-symbol={item.symbol}
                  >
                    <div className="feed-card-signal">
                      {isExplore ? (
                        <span
                          className="signal-explore"
                          style={{ display: 'inline-flex', alignItems: 'flex-start', gap: '6px' }}
                        >
                          <Compass
                            size={14}
                            aria-hidden="true"
                            style={{ flexShrink: 0, marginBlockStart: '3px' }}
                          />
                          <span>
                            Exploring:{' '}
                            {(item.probe_hypothesis ?? 'Testing structural factor').replace(
                              /^Exploring:\s*/i,
                              '',
                            )}
                          </span>
                        </span>
                      ) : isCold ? (
                        <span className="signal-cold">
                          {item.cluster_label ?? 'Nifty 500 archetype'}
                        </span>
                      ) : (
                        <span className="signal-exploit">
                          {item.cluster_label ?? 'Matches liked style'}
                        </span>
                      )}

                      <span className="num text-muted" style={{ flexShrink: 0, fontWeight: 600 }}>
                        {formatScore(item.affinity_score)}
                      </span>
                    </div>

                    <div className="feed-card-header">
                      <button
                        type="button"
                        className="setup-open-btn"
                        title={`Open ${item.symbol} chart and find similar setups`}
                        onClick={() => onOpenAndFindSimilar(item)}
                      >
                        <span className="setup-symbol-row">
                          <span className="setup-symbol">{item.symbol}</span>
                          {item.asset_type === 'stock' && (
                            <StockLogo symbol={item.symbol} size="sm" eager={idx < 6} />
                          )}
                        </span>
                        <span className="setup-sector">
                          {`${item.name} · ${item.sector}`}
                        </span>
                      </button>

                      <div className="setup-price-block">
                        <span className="mono" style={{ fontSize: 'var(--text-body)' }}>
                          {formatPrice(item.last_close)}
                        </span>
                        <span
                          className={`mono ${isUp ? 'text-bull' : 'text-bear'}`}
                          style={{ fontSize: 'var(--text-sm)' }}
                        >
                          {formatPct(item.change_pct)}
                        </span>
                      </div>
                    </div>

                    <DesktopFeedChartSlot
                      isActive={isActive}
                      symbol={item.symbol}
                      timeframe={item.timeframe}
                      sector={item.sector}
                      assetType={item.asset_type}
                      lastClose={item.last_close}
                      changePct={item.change_pct}
                      candles={item.mini_candles}
                      activeIndicators={activeIndicators}
                      theme={theme}
                    />

                    <p className="feed-explanation">{item.explanation}</p>

                    <div className="reason-line">
                      <span className="num">{format52wProximity(item.near_52w_high_pct)}</span>
                      {item.reasons
                        .filter((reason) => !/52w\s+high/i.test(reason))
                        .slice(0, 3)
                        .map((reason) => (
                          <span key={reason} className="reason-item">
                            · {reason}
                          </span>
                        ))}
                    </div>

                    <div className="feed-card-footer">
                      <button
                        type="button"
                        className="btn-subtle"
                        title={`Open ${item.symbol} in the Chart workspace`}
                        onClick={() => onOpenAndFindSimilar(item)}
                      >
                        <span>Open chart</span>
                        <ArrowUpRight size={14} aria-hidden="true" />
                      </button>

                      <div className="setup-actions">
                        <button
                          type="button"
                          className="feedback-btn like"
                          aria-pressed={liked}
                          aria-label={`Like ${item.symbol}`}
                          title={`Like ${item.symbol} setup`}
                          disabled={busy}
                          onClick={() => onFeedback(item, 'like')}
                        >
                          <ThumbsUp
                            size={14}
                            strokeWidth={1.85}
                            aria-hidden="true"
                            fill={liked ? 'currentColor' : 'none'}
                          />
                          <span>{liked ? 'Liked' : 'Like'}</span>
                        </button>
                        <button
                          type="button"
                          className="feedback-btn dislike"
                          aria-pressed={disliked}
                          aria-label={`Dislike ${item.symbol}`}
                          title={`Dislike ${item.symbol} setup`}
                          disabled={busy}
                          onClick={() => onFeedback(item, 'dislike')}
                        >
                          <ThumbsDown
                            size={14}
                            strokeWidth={1.85}
                            aria-hidden="true"
                            fill={disliked ? 'currentColor' : 'none'}
                          />
                          <span>{disliked ? 'Disliked' : 'Dislike'}</span>
                        </button>
                        <button
                          type="button"
                          className="watchlist-btn compact"
                          aria-pressed={watchlisted}
                          aria-label={`Watchlist ${item.symbol}`}
                          title={
                            watchlisted
                              ? `Remove ${item.symbol} from Watchlist`
                              : `Add ${item.symbol} to Watchlist`
                          }
                          disabled={watchlistBusy}
                          onClick={() => onToggleWatchlist(toWatchlistPayload(item))}
                        >
                          <Bookmark
                            size={17}
                            strokeWidth={1.85}
                            aria-hidden="true"
                            fill={watchlisted ? 'currentColor' : 'none'}
                          />
                        </button>
                        <button
                          type="button"
                          className="btn-subtle feed-share-btn"
                          aria-label={`Share ${item.symbol} chart`}
                          title={`Share ${item.symbol} chart link`}
                          onClick={() => onShare(item)}
                        >
                          <Send size={15} strokeWidth={1.85} aria-hidden="true" />
                        </button>
                      </div>
                    </div>
                  </article>
                );
              })}
            </div>
          ))}

        {!isFundamentalView && data && loadedItems.length > 0 && (
          <div className="feed-scroll-footer">
            <div ref={desktopSentinelRef} className="feed-sentinel" aria-hidden="true" />
            {loadingMore ? (
              <span className="num">Loading more stocks...</span>
            ) : hasMore ? (
              <button type="button" className="btn-subtle" onClick={onLoadMore}>
                Load more stocks ({loadedItems.length} of {effectiveTotal})
              </button>
            ) : (
              <span className="num">All {effectiveTotal} ranked stocks loaded</span>
            )}
          </div>
        )}
      </div>

      {detailDialog}
    </div>
  );
}
