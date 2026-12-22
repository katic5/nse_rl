import type { RefObject, SyntheticEvent } from 'react';
import {
  ArrowUpRight,
  Bookmark,
  ChevronLeft,
  ChevronRight,
  Compass,
  Maximize2,
  Send,
  ThumbsDown,
  ThumbsUp,
} from 'lucide-react';
import type {
  FeedbackAction,
  FinancialStatementsRecord,
  ForYouItem,
  FundamentalRecord,
  UniverseItem,
  WatchlistAddRequest,
} from '../types/api';
import { formatPct, formatPrice, formatScore } from '../lib/format';
import { ChartCanvasActions } from './ChartCanvasActions';
import { FundamentalCardBody } from './FundamentalCardBody';
import { FundamentalSheetDialog } from './FundamentalSheetDialog';
import { FundamentalStockRail } from './FundamentalStockRail';
import { StockLogo } from './StockLogo';
import '../styles/fundamental.css';

export interface FundamentalFeedWorkspaceProps {
  isMobile: boolean;
  loading: boolean;
  loadingMore: boolean;
  hasMore: boolean;
  effectiveTotal: number;
  loadedItems: ForYouItem[];
  safeSlideIdx: number;
  activeItem: ForYouItem | null;
  detailItem: ForYouItem | null;
  universeBySymbol?: ReadonlyMap<string, UniverseItem>;
  fundamentalsBySymbol: Record<string, FundamentalRecord>;
  financialsBySymbol: Record<string, FinancialStatementsRecord>;
  fundamentalsLoading: boolean;
  financialsLoading: boolean;
  watchlistedSymbols: ReadonlySet<string>;
  pendingFeedbackKey: string | null;
  pendingWatchlistSymbol: string | null;
  mobileScrollerRef: RefObject<HTMLDivElement | null>;
  desktopReportRef: RefObject<HTMLElement | null>;
  onMobileScroll: () => void;
  onSelectIndex: (idx: number) => void;
  onNext: () => void;
  onLoadMore: () => void;
  onOpenAndFindSimilar: (item: ForYouItem) => void;
  onFeedback: (item: ForYouItem, action: FeedbackAction) => void;
  onMobileFeedback: (item: ForYouItem, action: FeedbackAction, idx: number) => void;
  onToggleWatchlist: (item: WatchlistAddRequest) => void;
  onShare: (item: ForYouItem) => void;
  onSwitchToTechnical: () => void;
  onOpenDetail: (item: ForYouItem) => void;
  onCloseDetail: () => void;
  onPrefetchSymbol: (symbol: string) => void;
  onCancelSwipeHint: () => void;
}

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

function stopMobileGesture(e: SyntheticEvent): void {
  e.stopPropagation();
}

export function FundamentalFeedWorkspace({
  isMobile,
  loading,
  loadingMore,
  hasMore,
  effectiveTotal,
  loadedItems,
  safeSlideIdx,
  activeItem,
  detailItem,
  universeBySymbol,
  fundamentalsBySymbol,
  financialsBySymbol,
  fundamentalsLoading,
  financialsLoading,
  watchlistedSymbols,
  pendingFeedbackKey,
  pendingWatchlistSymbol,
  mobileScrollerRef,
  desktopReportRef,
  onMobileScroll,
  onSelectIndex,
  onNext,
  onLoadMore,
  onOpenAndFindSimilar,
  onFeedback,
  onMobileFeedback,
  onToggleWatchlist,
  onShare,
  onSwitchToTechnical,
  onOpenDetail,
  onCloseDetail,
  onPrefetchSymbol,
  onCancelSwipeHint,
}: FundamentalFeedWorkspaceProps) {
  const detailMeta = detailItem ? universeBySymbol?.get(detailItem.symbol) : undefined;

  const detailDialog = (
    <FundamentalSheetDialog
      open={detailItem !== null}
      onClose={onCloseDetail}
      symbol={detailItem?.symbol ?? ''}
      name={detailItem?.name ?? ''}
      sector={detailItem?.sector ?? ''}
      lastClose={detailItem?.last_close ?? null}
      changePct={detailItem?.change_pct ?? null}
      high52w={detailMeta?.high_52w ?? null}
      low52w={detailMeta?.low_52w ?? null}
      near52wHighPct={detailItem?.near_52w_high_pct ?? null}
      record={detailItem ? fundamentalsBySymbol[detailItem.symbol] : null}
      statements={detailItem ? financialsBySymbol[detailItem.symbol] : null}
      loading={fundamentalsLoading}
      statementsLoading={financialsLoading}
      onOpenChart={
        detailItem
          ? () => {
              const target = detailItem;
              onCloseDetail();
              onOpenAndFindSimilar(target);
            }
          : undefined
      }
    />
  );

  if (isMobile) {
    if (loading && loadedItems.length === 0) {
      return (
        <>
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
          {detailDialog}
        </>
      );
    }

    if (!activeItem) {
      return detailDialog;
    }

    const item = activeItem;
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
      <>
        <div
          ref={mobileScrollerRef}
          className="feed-snap-scroller is-fundamental"
          onScroll={onMobileScroll}
          aria-label={`${item.symbol} fundamentals`}
        >
          <section
            key={`${item.symbol}-${item.timeframe}-${item.window_end}`}
            className="feed-mobile-fund-single"
            data-symbol={item.symbol}
            aria-label={`${item.symbol} fundamentals ${safeSlideIdx + 1} of ${effectiveTotal}`}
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
                      onCancelSwipeHint();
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
                onOpenDetail={() => onOpenDetail(item)}
                onInteract={onCancelSwipeHint}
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
                  onLike={() => onMobileFeedback(item, 'like', safeSlideIdx)}
                  onDislike={() => onMobileFeedback(item, 'dislike', safeSlideIdx)}
                  onToggleWatchlist={() => {
                    onCancelSwipeHint();
                    onToggleWatchlist(toWatchlistPayload(item));
                  }}
                  onShare={() => {
                    onCancelSwipeHint();
                    onShare(item);
                  }}
                />
              </div>

              <nav className="fund-stock-pager is-mobile" aria-label="Switch stock">
                <button
                  type="button"
                  className="btn-subtle fund-pager-btn"
                  disabled={!prevItem}
                  aria-label={
                    prevItem ? `Previous stock: ${prevItem.symbol}` : 'No previous stock'
                  }
                  onPointerEnter={() => prevItem && onPrefetchSymbol(prevItem.symbol)}
                  onFocus={() => prevItem && onPrefetchSymbol(prevItem.symbol)}
                  onClick={() => onSelectIndex(safeSlideIdx - 1)}
                >
                  <ChevronLeft size={15} aria-hidden="true" />
                  <span className="fund-pager-label">
                    {prevItem ? prevItem.symbol : 'Prev'}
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
                    nextItem
                      ? `Next stock: ${nextItem.symbol}`
                      : hasMore
                        ? 'Load next stock'
                        : 'No next stock'
                  }
                  onPointerEnter={() => nextItem && onPrefetchSymbol(nextItem.symbol)}
                  onFocus={() => nextItem && onPrefetchSymbol(nextItem.symbol)}
                  onClick={onNext}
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
                  onClick={onSwitchToTechnical}
                >
                  Browse stocks in Technical tab
                </button>
              </div>
            </div>
          </section>
        </div>
        {detailDialog}
      </>
    );
  }

  // Desktop / Tablet Fundamental Master–Detail Workspace
  if (loading && loadedItems.length === 0) {
    return (
      <>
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
                <div
                  key={idx}
                  className="skeleton-bar"
                  style={{ inlineSize: `${72 + (idx % 3) * 8}%`, blockSize: '28px' }}
                />
              ))}
            </div>
          </div>
          <div className="feed-card is-fundamental is-single-stock" aria-hidden="true">
            <div className="skeleton-bar" style={{ inlineSize: '36%', blockSize: '20px' }} />
            <div className="skeleton-bar" style={{ inlineSize: '84%' }} />
            <div className="skeleton-chart" style={{ blockSize: '220px' }} />
          </div>
        </div>
        {detailDialog}
      </>
    );
  }

  if (!activeItem) {
    return detailDialog;
  }

  const item = activeItem;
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
    <>
      <div className="fund-workspace">
        <FundamentalStockRail
          items={loadedItems}
          activeIndex={safeSlideIdx}
          totalEligible={effectiveTotal}
          hasMore={hasMore}
          loadingMore={loadingMore}
          watchlistedSymbols={watchlistedSymbols}
          onSelectIndex={onSelectIndex}
          onLoadMore={onLoadMore}
          onPrefetchSymbol={onPrefetchSymbol}
        />

        <article
          ref={desktopReportRef}
          key={`${item.symbol}-${item.timeframe}-${item.window_end}`}
          className={`feed-card is-fundamental is-single-stock${isExplore ? ' is-explore' : ''}`}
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
            onOpenDetail={() => onOpenDetail(item)}
          />

          <nav className="fund-stock-pager" aria-label="Switch stock">
            <button
              type="button"
              className="btn-subtle fund-pager-btn"
              disabled={!prevItem}
              aria-label={
                prevItem ? `Previous stock: ${prevItem.symbol}` : 'No previous stock'
              }
              onPointerEnter={() => prevItem && onPrefetchSymbol(prevItem.symbol)}
              onFocus={() => prevItem && onPrefetchSymbol(prevItem.symbol)}
              onClick={() => onSelectIndex(safeSlideIdx - 1)}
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
              aria-label={nextItem ? `Next stock: ${nextItem.symbol}` : 'Load next stock'}
              onPointerEnter={() => nextItem && onPrefetchSymbol(nextItem.symbol)}
              onFocus={() => nextItem && onPrefetchSymbol(nextItem.symbol)}
              onClick={onNext}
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
      {detailDialog}
    </>
  );
}
