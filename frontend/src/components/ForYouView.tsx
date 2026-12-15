import { useEffect, useId, useMemo, useRef, useState } from 'react';
import {
  ArrowUpRight,
  ChevronsUp,
  Compass,
  RefreshCw,
  SlidersHorizontal,
  ThumbsDown,
  ThumbsUp,
  X,
} from 'lucide-react';
import type {
  FeedbackAction,
  ForYouItem,
  ForYouMode,
  ForYouResponse,
  Timeframe,
} from '../types/api';
import type { ResolvedTheme } from '../lib/theme';
import { format52wProximity, formatPct, formatPrice, formatScore } from '../lib/format';
import { DesktopFeedChartSlot, FeedTradingViewChart } from './FeedTradingViewChart';

interface ForYouViewProps {
  isActive: boolean;
  data: ForYouResponse | null;
  loading: boolean;
  loadingMore: boolean;
  hasMore: boolean;
  totalEligible: number;
  dirty: boolean;
  error: string | null;
  timeframe: Timeframe;
  mode: ForYouMode;
  theme: ResolvedTheme;
  onChangeTimeframe: (
    tf: Timeframe,
    pinnedSymbol?: string | null,
    pinnedTemplate?: ForYouItem | null,
  ) => void;
  onChangeMode: (mode: ForYouMode) => void;
  onRefresh: () => void;
  onLoadMore: () => void;
  onOpenAndFindSimilar: (item: ForYouItem) => void;
  onFeedback: (item: ForYouItem, action: FeedbackAction) => void;
  pendingFeedbackKey: string | null;
}

const STAGE_LABEL: Record<string, string> = {
  cold_start: 'Cold start exploration',
  warming_up: 'Warming up taste model',
  personalized: 'Personalized model active',
  multi_modal: 'Multi-modal taste clusters active',
};

const SWIPE_HINT_START_DELAY_MS = 1000;
const SWIPE_HINT_SCROLL_ARM_MS = 180;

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

export function ForYouView({
  isActive,
  data,
  loading,
  loadingMore,
  hasMore,
  totalEligible,
  dirty,
  error,
  timeframe,
  mode,
  theme,
  onChangeTimeframe,
  onChangeMode,
  onRefresh,
  onLoadMore,
  onOpenAndFindSimilar,
  onFeedback,
  pendingFeedbackKey,
}: ForYouViewProps) {
  const isMobile = useIsMobileFeed();
  const [selectedClusterId, setSelectedClusterId] = useState<string | null>(null);
  const [showAllFactors, setShowAllFactors] = useState(false);

  // Mobile vertical snap feed state
  const [tasteSheetOpen, setTasteSheetOpen] = useState(false);
  const [activeSlideIndex, setActiveSlideIndex] = useState(0);

  const desktopGridRef = useRef<HTMLDivElement | null>(null);
  const desktopSentinelRef = useRef<HTMLDivElement | null>(null);
  const mobileShellRef = useRef<HTMLDivElement | null>(null);
  const mobileScrollerRef = useRef<HTMLDivElement | null>(null);
  const nudgeTargetRef = useRef<HTMLDivElement | null>(null);
  const tasteDialogRef = useRef<HTMLDialogElement | null>(null);
  const tasteTitleId = useId();
  const scrollRafRef = useRef<number | null>(null);
  const autoAdvanceTimerRef = useRef<number | null>(null);
  const savedMobileScrollTopRef = useRef<number>(0);
  const playedSwipeHintForVisitRef = useRef<boolean>(false);
  const cancelSwipeHintRef = useRef<(() => void) | null>(null);

  const profile = data?.taste_profile ?? null;
  const totalFeedback = (profile?.total_likes ?? 0) + (profile?.total_dislikes ?? 0);

  const sortedBeliefs = useMemo(() => {
    const raw = profile?.factor_beliefs ?? [];
    const tier: Record<string, number> = { liked: 0, disliked: 0, exploring: 1, neutral: 2 };
    return [...raw].sort(
      (a, b) =>
        (tier[a.status] ?? 2) - (tier[b.status] ?? 2) ||
        Math.abs(b.weight) - Math.abs(a.weight) ||
        a.uncertainty - b.uncertainty,
    );
  }, [profile]);

  const visibleBeliefs = useMemo(
    () => (showAllFactors ? sortedBeliefs : sortedBeliefs.slice(0, 8)),
    [sortedBeliefs, showAllFactors],
  );

  const loadedItems = useMemo(() => data?.items ?? [], [data]);
  const effectiveTotal = Math.max(totalEligible, loadedItems.length);

  const visibleItems = useMemo(() => {
    if (!selectedClusterId) return loadedItems;
    return loadedItems.filter((item) => item.cluster_id === selectedClusterId);
  }, [loadedItems, selectedClusterId]);

  const safeSlideIdx =
    visibleItems.length > 0 ? Math.min(activeSlideIndex, visibleItems.length - 1) : 0;

  const safeSlideIdxRef = useRef(safeSlideIdx);
  useEffect(() => {
    safeSlideIdxRef.current = safeSlideIdx;
  }, [safeSlideIdx]);

  // Restore exact mobile snap slide scroll position only when Feed becomes active again
  const wasActiveRef = useRef(isActive);
  useEffect(() => {
    const becameActive = isActive && !wasActiveRef.current;
    wasActiveRef.current = isActive;
    if (!becameActive || !isMobile) return;
    const rafId = requestAnimationFrame(() => {
      const scroller = mobileScrollerRef.current;
      if (!scroller) return;
      const slides = scroller.querySelectorAll<HTMLElement>('.feed-snap-slide');
      const targetTop =
        slides[safeSlideIdxRef.current]?.offsetTop ?? savedMobileScrollTopRef.current;
      if (Math.abs(scroller.scrollTop - targetTop) > 1) {
        scroller.scrollTo({ top: targetTop, behavior: 'auto' });
      }
    });
    return () => cancelAnimationFrame(rafId);
  }, [isActive, isMobile]);

  // Desktop infinite scroll observer
  useEffect(() => {
    if (!isActive || isMobile) return;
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
  }, [isActive, isMobile, hasMore, loadingMore, loading, onLoadMore, loadedItems.length]);

  // Mobile auto-prefetch whenever user approaches within 5 slides of loaded items
  useEffect(() => {
    if (!isActive || !isMobile) return;
    if (!hasMore || loadingMore || loading) return;
    if (visibleItems.length === 0) return;
    if (safeSlideIdx >= visibleItems.length - 5) {
      onLoadMore();
    }
  }, [isActive, isMobile, safeSlideIdx, visibleItems.length, hasMore, loadingMore, loading, onLoadMore]);

  // Native <dialog> sync for mobile Taste Profile sheet
  useEffect(() => {
    const dialog = tasteDialogRef.current;
    if (!dialog) return;
    if (tasteSheetOpen) {
      if (!dialog.open) dialog.showModal();
    } else if (dialog.open) {
      dialog.close();
    }
  }, [tasteSheetOpen]);

  // Safari fallback for closedby="any" light dismiss
  useEffect(() => {
    if (!isMobile) return;
    const dialog = tasteDialogRef.current;
    if (!dialog || 'closedBy' in HTMLDialogElement.prototype) return;

    const isOutside = (e: PointerEvent) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };

    let pressedOutside = false;
    const onPointerDown = (e: PointerEvent) => {
      pressedOutside = isOutside(e);
    };
    const onPointerUp = (e: PointerEvent) => {
      if (pressedOutside && isOutside(e)) {
        dialog.close();
      }
      pressedOutside = false;
    };

    dialog.addEventListener('pointerdown', onPointerDown);
    dialog.addEventListener('pointerup', onPointerUp);
    return () => {
      dialog.removeEventListener('pointerdown', onPointerDown);
      dialog.removeEventListener('pointerup', onPointerUp);
    };
  }, [isMobile]);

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

  const hasNextMobileSlide = visibleItems.length > safeSlideIdx + 1;

  // Every-visit 2.4s Instagram Reels / YouTube Shorts style upward drag-peek swipe gesture on mobile Feed
  useEffect(() => {
    if (!isActive) {
      playedSwipeHintForVisitRef.current = false;
      cancelSwipeHintRef.current?.();
      return;
    }
    if (!isMobile || !hasNextMobileSlide) return;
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
  }, [isActive, isMobile, hasNextMobileSlide]);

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
    onFeedback(item, action);

    if (idx + 1 >= visibleItems.length - 5 && hasMore && !loadingMore && !loading) {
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

  const handleModeChange = (nextMode: ForYouMode) => {
    setSelectedClusterId(null);
    resetMobileScroll();
    onChangeMode(nextMode);
  };

  const findDesktopPinnedItem = (): ForYouItem | null => {
    if (visibleItems.length === 0) return null;
    const grid = desktopGridRef.current;
    if (!grid) return visibleItems[0];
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
      const match = visibleItems.find((item) => item.symbol === bestSymbol);
      if (match) return match;
    }
    return visibleItems[0];
  };

  const handleTimeframeChange = (nextTf: Timeframe) => {
    if (nextTf === timeframe) return;
    const pinnedItem = isMobile ? (visibleItems[safeSlideIdx] ?? null) : findDesktopPinnedItem();
    setSelectedClusterId(null);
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

  const handleRefreshClick = () => {
    resetMobileScroll();
    onRefresh();
  };

  const handleMobileScroll = () => {
    if (!isActive) return;
    if (scrollRafRef.current !== null) return;
    scrollRafRef.current = requestAnimationFrame(() => {
      scrollRafRef.current = null;
      const scroller = mobileScrollerRef.current;
      if (!scroller) return;
      const slideHeight = scroller.clientHeight;
      if (slideHeight <= 0) return;
      savedMobileScrollTopRef.current = scroller.scrollTop;
      const nextIdx = Math.max(
        0,
        Math.min(visibleItems.length - 1, Math.round(scroller.scrollTop / slideHeight)),
      );
      setActiveSlideIndex(nextIdx);
      if (nextIdx >= visibleItems.length - 5 && hasMore && !loadingMore && !loading) {
        onLoadMore();
      }
    });
  };

  const renderFactorBars = () => (
    <div className="factor-list">
      {visibleBeliefs.map((fb) => {
        const clamped = Math.max(-1, Math.min(1, fb.weight));
        const magnitudePct = Math.abs(clamped) * 50;
        const leftPct = clamped >= 0 ? 50 : 50 - magnitudePct;
        const barColor =
          fb.status === 'exploring'
            ? 'var(--accent-warm)'
            : clamped >= 0
              ? 'var(--bull)'
              : 'var(--bear)';

        const statusText =
          fb.status === 'exploring'
            ? 'Exploring'
            : fb.status === 'liked'
              ? 'Liked'
              : fb.status === 'disliked'
                ? 'Disliked'
                : 'Neutral';

        const statusClass =
          fb.status === 'exploring'
            ? 'text-warm'
            : fb.status === 'liked'
              ? 'text-bull'
              : fb.status === 'disliked'
                ? 'text-bear'
                : 'text-muted';

        return (
          <div key={fb.factor} className="factor-item">
            <div className="factor-label-row">
              <span className="factor-name">{fb.label}</span>
              <span className={statusClass} style={{ fontSize: 'var(--text-sm)' }}>
                {statusText}
              </span>
            </div>
            <div className="factor-track" aria-hidden="true">
              <span className="factor-center-tick" />
              <span
                className="factor-bar"
                style={{
                  insetInlineStart: `${leftPct}%`,
                  inlineSize: `${Math.max(4, magnitudePct)}%`,
                  backgroundColor: barColor,
                  opacity: fb.status === 'neutral' ? 0.45 : 0.9,
                }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );

  // -------------------------------------------------------------------------
  // Mobile View (<= 768px): Full-Bleed TradingView Vertical Snap Feed
  // -------------------------------------------------------------------------
  if (isMobile) {
    const displayTotal = selectedClusterId ? visibleItems.length : effectiveTotal;

    return (
      <div ref={mobileShellRef} className="feed-mobile-shell" aria-label="Feed">
        <h1 className="visually-hidden">Feed</h1>

        <div className="feed-mobile-topbar">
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

          <select
            className="feed-mobile-select"
            aria-label="Feed recommendation mode"
            value={mode}
            onChange={(e) => handleModeChange(e.target.value as ForYouMode)}
          >
            <option value="all">All</option>
            <option value="exploit">Matches</option>
            <option value="explore">Explore</option>
          </select>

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

            <button
              type="button"
              className={`btn-subtle feed-taste-btn${selectedClusterId ? ' is-active' : ''}`}
              onClick={() => setTasteSheetOpen(true)}
              aria-label="Open Taste profile"
              title="View your Taste profile and factor affinities"
            >
              <SlidersHorizontal size={14} aria-hidden="true" />
              <span>Taste</span>
              {totalFeedback > 0 && <span className="feed-taste-dot" aria-hidden="true" />}
            </button>

            <span className="feed-mobile-counter num" aria-live="polite">
              {visibleItems.length > 0 ? `${safeSlideIdx + 1} / ${displayTotal}` : `0 / ${displayTotal}`}
            </span>
          </div>
        </div>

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

        {loading && loadedItems.length === 0 ? (
          <div className="feed-snap-scroller" role="progressbar" aria-label="Loading Feed">
            <div className="feed-snap-inner">
              <div className="feed-snap-slide">
                <div className="mobile-tv-stage is-placeholder" data-theme={theme}>
                  <div className="skeleton-chart" style={{ flex: 1, borderRadius: 0 }} />
                </div>
                <div className="feed-mobile-actions">
                  <div className="skeleton-bar" style={{ blockSize: '48px', borderRadius: '14px' }} />
                  <div className="skeleton-bar" style={{ blockSize: '48px', borderRadius: '14px' }} />
                </div>
              </div>
            </div>
          </div>
        ) : visibleItems.length === 0 ? (
          <div className="feed-mobile-empty">
            <h2 className="section-heading">No setups match this filter</h2>
            <p>Switch to All styles or another mode to browse Nifty 500 setups.</p>
            {selectedClusterId ? (
              <button
                type="button"
                className="btn-subtle"
                onClick={() => {
                  setSelectedClusterId(null);
                  resetMobileScroll();
                }}
              >
                Show all styles
              </button>
            ) : (
              <button type="button" className="btn-subtle" onClick={handleRefreshClick}>
                Refresh feed
              </button>
            )}
          </div>
        ) : (
          <div
            ref={mobileScrollerRef}
            className="feed-snap-scroller"
            onScroll={handleMobileScroll}
            aria-label="Ranked setups feed"
          >
            <div ref={nudgeTargetRef} className="feed-snap-inner">
              {visibleItems.map((item, idx) => {
                const liked = item.current_feedback?.action === 'like';
                const disliked = item.current_feedback?.action === 'dislike';
                const busy = pendingFeedbackKey === `${item.symbol}:${item.timeframe}`;
                const shouldMountChart = isActive && Math.abs(idx - safeSlideIdx) <= 1;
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
                        indicators={item.mini_indicators}
                        theme={theme}
                        onOpenChart={() => onOpenAndFindSimilar(item)}
                        onDoubleTapLike={() => handleMobileFeedback(item, 'like', idx)}
                      />
                    ) : (
                      <div className="mobile-tv-stage is-placeholder" data-theme={theme}>
                        <div className="mobile-tv-corner">
                          <div className="mobile-tv-symbol-line">
                            <span>
                              {item.symbol} · {item.timeframe} · {sectorTag}
                            </span>
                          </div>
                          <div className={`mobile-tv-price-line num ${isUp ? 'is-bull' : 'is-bear'}`}>
                            <span>{formatPrice(item.last_close)}</span>
                            <span>({formatPct(item.change_pct)})</span>
                          </div>
                        </div>
                      </div>
                    )}

                    <div className="feed-mobile-actions">
                      <button
                        type="button"
                        className="feedback-btn dislike feed-mobile-action-btn"
                        aria-pressed={disliked}
                        aria-label={`Dislike ${item.symbol}`}
                        disabled={busy}
                        onClick={() => handleMobileFeedback(item, 'dislike', idx)}
                      >
                        <ThumbsDown size={17} aria-hidden="true" />
                        <span>{disliked ? 'Disliked' : 'Dislike'}</span>
                      </button>

                      <button
                        type="button"
                        className="feedback-btn like feed-mobile-action-btn"
                        aria-pressed={liked}
                        aria-label={`Like ${item.symbol}`}
                        disabled={busy}
                        onClick={() => handleMobileFeedback(item, 'like', idx)}
                      >
                        <ThumbsUp size={17} aria-hidden="true" />
                        <span>{liked ? 'Liked' : 'Like'}</span>
                      </button>
                    </div>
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

        {/* Minimal animated upward double-chevron swipe indicator active only during the 2.4s drag-peek */}
        <div className="feed-swipe-cue" aria-hidden="true">
          <span className="feed-swipe-cue-pill">
            <ChevronsUp size={20} />
          </span>
        </div>

        {/* Native Taste Profile Sheet Dialog */}
        <dialog
          ref={tasteDialogRef}
          className="modal-dialog taste-dialog"
          aria-labelledby={tasteTitleId}
          onClose={() => {
            if (tasteDialogRef.current) tasteDialogRef.current.returnValue = '';
            setTasteSheetOpen(false);
          }}
          {...({ closedby: 'any' } as Record<string, string>)}
        >
          <div className="modal-header">
            <h2 id={tasteTitleId} className="modal-title">
              Taste profile
            </h2>
            <button
              type="button"
              className="btn-subtle"
              aria-label="Close taste profile"
              onClick={() => tasteDialogRef.current?.close()}
            >
              <X size={16} aria-hidden="true" />
            </button>
          </div>

          {profile && (
            <div className="taste-dialog-body">
              <div className="taste-col">
                <span className="text-accent" style={{ fontSize: 'var(--text-sm)', fontWeight: 600 }}>
                  {STAGE_LABEL[profile.learning_stage] ?? profile.learning_stage}
                </span>

                <p className="taste-summary">
                  {totalFeedback === 0
                    ? 'Like or dislike a few setups in the Feed to teach the engine your eye. Showing diverse Nifty 500 archetypes to start.'
                    : profile.summary}
                </p>

                <div className="taste-counts">
                  <span>
                    <strong className="num text-bull">{profile.total_likes}</strong> liked
                  </span>
                  <span>
                    <strong className="num text-bear">{profile.total_dislikes}</strong> disliked
                  </span>
                  {data && <span className="num">{Math.round(data.compute_ms)}ms scan</span>}
                </div>

                {profile.clusters.length > 0 && (
                  <div>
                    <p className="popover-group-title">Discovered preference clusters</p>
                    <div className="cluster-filters">
                      <button
                        type="button"
                        className="cluster-filter-btn"
                        aria-pressed={selectedClusterId === null}
                        onClick={() => {
                          setSelectedClusterId(null);
                          resetMobileScroll();
                          tasteDialogRef.current?.close();
                        }}
                      >
                        All styles ({effectiveTotal})
                      </button>
                      {profile.clusters.map((cluster) => (
                        <button
                          key={cluster.id}
                          type="button"
                          className="cluster-filter-btn"
                          aria-pressed={selectedClusterId === cluster.id}
                          onClick={() => {
                            setSelectedClusterId((prev) =>
                              prev === cluster.id ? null : cluster.id,
                            );
                            resetMobileScroll();
                            tasteDialogRef.current?.close();
                          }}
                        >
                          <span>{cluster.label}</span>
                          <span className="num text-muted">({cluster.size})</span>
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>

              <div className="taste-col">
                <div className="factor-head-row">
                  <h3 className="section-heading">Factor affinities</h3>
                  {sortedBeliefs.length > 8 && (
                    <button
                      type="button"
                      className="factor-toggle-btn num"
                      aria-expanded={showAllFactors}
                      onClick={() => setShowAllFactors((prev) => !prev)}
                    >
                      {showAllFactors ? 'Show fewer' : `Show all ${sortedBeliefs.length} factors`}
                    </button>
                  )}
                </div>
                {renderFactorBars()}
              </div>
            </div>
          )}
        </dialog>
      </div>
    );
  }

  // -------------------------------------------------------------------------
  // Desktop View (>= 769px): Spacious Visual-First Ranked TradingView Feed
  // -------------------------------------------------------------------------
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
          <div className="segmented" role="group" aria-label="Feed filter">
            {(
              [
                ['all', 'All'],
                ['exploit', 'Best matches'],
                ['explore', 'Exploring'],
              ] as const
            ).map(([value, label]) => (
              <button
                key={value}
                type="button"
                className="segmented-item"
                aria-pressed={mode === value}
                onClick={() => handleModeChange(value)}
              >
                {label}
              </button>
            ))}
          </div>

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

      {/* Streamlined Taste Profile Strip */}
      {profile && (
        <section className="taste-strip" aria-label="Taste profile">
          <div className="taste-col">
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '8px' }}>
              <h2 className="section-heading">Taste profile</h2>
              <span className="text-accent" style={{ fontSize: 'var(--text-sm)', fontWeight: 500 }}>
                {STAGE_LABEL[profile.learning_stage] ?? profile.learning_stage}
              </span>
            </div>

            <p className="taste-summary">
              {totalFeedback === 0
                ? 'Like or dislike a few setups below to teach the engine your eye. Showing diverse Nifty 500 archetypes to get you started.'
                : profile.summary}
            </p>

            <div className="taste-counts">
              <span>
                <strong className="num text-bull">{profile.total_likes}</strong> liked
              </span>
              <span>
                <strong className="num text-bear">{profile.total_dislikes}</strong> disliked
              </span>
              {data && <span className="num">{Math.round(data.compute_ms)}ms scan</span>}
            </div>

            {profile.clusters.length > 0 && (
              <div>
                <p className="popover-group-title">Discovered preference clusters</p>
                <div className="cluster-filters">
                  <button
                    type="button"
                    className="cluster-filter-btn"
                    aria-pressed={selectedClusterId === null}
                    onClick={() => setSelectedClusterId(null)}
                  >
                    All styles ({effectiveTotal})
                  </button>
                  {profile.clusters.map((cluster) => (
                    <button
                      key={cluster.id}
                      type="button"
                      className="cluster-filter-btn"
                      aria-pressed={selectedClusterId === cluster.id}
                      onClick={() =>
                        setSelectedClusterId((prev) => (prev === cluster.id ? null : cluster.id))
                      }
                    >
                      <span>{cluster.label}</span>
                      <span className="num text-muted">({cluster.size})</span>
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>

          <div className="taste-col">
            <div className="factor-head-row">
              <h2 className="section-heading">Factor affinities</h2>
              {sortedBeliefs.length > 8 ? (
                <button
                  type="button"
                  className="factor-toggle-btn num"
                  aria-expanded={showAllFactors}
                  onClick={() => setShowAllFactors((prev) => !prev)}
                >
                  {showAllFactors ? 'Show fewer' : `Show all ${sortedBeliefs.length} factors`}
                </button>
              ) : (
                <span className="text-muted" style={{ fontSize: 'var(--text-sm)' }}>
                  Learned weights and active probes
                </span>
              )}
            </div>

            {renderFactorBars()}
          </div>
        </section>
      )}

      {data && (
        <div className="feed-status-bar">
          <span className="num">
            {selectedClusterId
              ? `Showing ${visibleItems.length} filtered stocks (${loadedItems.length} of ${effectiveTotal} loaded)`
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

      {loading && loadedItems.length === 0 && (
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
      )}

      {!loading && data && visibleItems.length === 0 && (
        <div className="empty-state">
          <h2 className="section-heading">No setups match this filter</h2>
          <p>Switch to All styles or load more setups to browse available Nifty 500 charts.</p>
          <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
            {selectedClusterId && (
              <button
                type="button"
                className="btn-subtle"
                onClick={() => setSelectedClusterId(null)}
              >
                Show all styles
              </button>
            )}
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

      {visibleItems.length > 0 && (
        <div ref={desktopGridRef} className="card-grid feed-grid">
          {visibleItems.map((item) => {
            const isUp = item.change_pct >= 0;
            const isExplore = item.recommendation_type === 'explore';
            const isCold = item.recommendation_type === 'cold_start';
            const liked = item.current_feedback?.action === 'like';
            const disliked = item.current_feedback?.action === 'dislike';
            const busy = pendingFeedbackKey === `${item.symbol}:${item.timeframe}`;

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
                    <span className="setup-symbol">{item.symbol}</span>
                    <span className="setup-sector">
                      {item.name} · {item.sector}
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
                  indicators={item.mini_indicators}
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
                      <ThumbsUp size={14} aria-hidden="true" />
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
                      <ThumbsDown size={14} aria-hidden="true" />
                      <span>{disliked ? 'Disliked' : 'Dislike'}</span>
                    </button>
                  </div>
                </div>
              </article>
            );
          })}
        </div>
      )}

      {data && loadedItems.length > 0 && (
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
  );
}
