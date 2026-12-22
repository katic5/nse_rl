import { memo, useEffect, useRef } from 'react';
import { Bookmark, ThumbsDown, ThumbsUp } from 'lucide-react';
import type { ForYouItem } from '../types/api';
import { formatPct, formatPrice } from '../lib/format';
import { StockLogo } from './StockLogo';

export interface FundamentalStockRailProps {
  items: ForYouItem[];
  activeIndex: number;
  totalEligible: number;
  hasMore: boolean;
  loadingMore: boolean;
  watchlistedSymbols: ReadonlySet<string>;
  onSelectIndex: (idx: number) => void;
  onLoadMore: () => void;
  onPrefetchSymbol?: (symbol: string) => void;
}

export const FundamentalStockRail = memo(function FundamentalStockRail({
  items,
  activeIndex,
  totalEligible,
  hasMore,
  loadingMore,
  watchlistedSymbols,
  onSelectIndex,
  onLoadMore,
  onPrefetchSymbol,
}: FundamentalStockRailProps) {
  const listRef = useRef<HTMLDivElement | null>(null);
  const sentinelRef = useRef<HTMLDivElement | null>(null);

  // Infinite-scroll observer scoped strictly to the left stock selector rail
  useEffect(() => {
    const list = listRef.current;
    const sentinel = sentinelRef.current;
    if (!list || !sentinel) return;
    if (!hasMore || loadingMore) return;

    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) {
          onLoadMore();
        }
      },
      { root: list, rootMargin: '240px 0px' },
    );

    observer.observe(sentinel);
    return () => observer.disconnect();
  }, [hasMore, loadingMore, onLoadMore, items.length]);

  // Keep the active stock visible inside the rail without scrolling the main window
  useEffect(() => {
    const list = listRef.current;
    if (!list) return;
    const activeBtn = list.querySelector<HTMLElement>('[aria-current="true"]');
    if (!activeBtn) return;

    const listRect = list.getBoundingClientRect();
    const itemRect = activeBtn.getBoundingClientRect();
    const padding = 8;

    if (itemRect.top < listRect.top + padding) {
      list.scrollTop -= listRect.top + padding - itemRect.top;
    } else if (itemRect.bottom > listRect.bottom - padding) {
      list.scrollTop += itemRect.bottom - (listRect.bottom - padding);
    }
  }, [activeIndex, items.length]);

  const displayTotal = Math.max(totalEligible, items.length);

  return (
    <aside className="fund-stock-rail" aria-label="Ranked stocks">
      <div className="fund-rail-header">
        <span className="fund-rail-title">Ranked stocks</span>
        <span className="fund-rail-counter num">
          {items.length > 0 ? `${activeIndex + 1} / ${displayTotal}` : `0 / ${displayTotal}`}
        </span>
      </div>

      <div ref={listRef} className="fund-rail-list">
        <nav aria-label="Select a stock for fundamental analysis">
          <ul className="fund-rail-items">
            {items.map((item, idx) => {
              const isSelected = idx === activeIndex;
              const isUp = item.change_pct >= 0;
              const feedback = item.current_feedback?.action ?? null;
              const watchlisted = watchlistedSymbols.has(item.symbol);

              return (
                <li key={`${item.symbol}-${item.timeframe}-${item.window_end}`}>
                  <button
                    type="button"
                    className={`fund-rail-item${isSelected ? ' is-active' : ''}`}
                    aria-current={isSelected ? 'true' : undefined}
                    onPointerEnter={() => onPrefetchSymbol?.(item.symbol)}
                    onFocus={() => onPrefetchSymbol?.(item.symbol)}
                    onClick={() => onSelectIndex(idx)}
                  >
                    <span className="fund-rail-item-top">
                      <span className="fund-rail-symbol-row">
                        <span className="fund-rail-symbol">{item.symbol}</span>
                        {item.asset_type === 'stock' && (
                          <StockLogo symbol={item.symbol} size="sm" eager={idx < 6} />
                        )}
                      </span>
                      <span className="fund-rail-price mono">{formatPrice(item.last_close)}</span>
                    </span>

                    <span className="fund-rail-item-bottom">
                      <span className="fund-rail-name">{item.name}</span>
                      <span className="fund-rail-right-meta">
                        {feedback === 'like' && (
                          <ThumbsUp
                            size={11}
                            aria-label="Liked"
                            className="fund-rail-tag is-like"
                            fill="currentColor"
                          />
                        )}
                        {feedback === 'dislike' && (
                          <ThumbsDown
                            size={11}
                            aria-label="Disliked"
                            className="fund-rail-tag is-dislike"
                            fill="currentColor"
                          />
                        )}
                        {watchlisted && (
                          <Bookmark
                            size={11}
                            aria-label="Watchlisted"
                            className="fund-rail-tag is-watchlist"
                            fill="currentColor"
                          />
                        )}
                        <span className={`fund-rail-chg mono ${isUp ? 'text-bull' : 'text-bear'}`}>
                          {formatPct(item.change_pct)}
                        </span>
                      </span>
                    </span>
                  </button>
                </li>
              );
            })}
          </ul>
        </nav>

        <div className="fund-rail-footer">
          <div ref={sentinelRef} className="feed-sentinel" aria-hidden="true" />
          {loadingMore ? (
            <span className="num text-muted">Loading more...</span>
          ) : hasMore ? (
            <button type="button" className="btn-subtle fund-rail-load-btn" onClick={onLoadMore}>
              Load more ({items.length} / {displayTotal})
            </button>
          ) : (
            <span className="num text-muted">All {displayTotal} stocks loaded</span>
          )}
        </div>
      </div>
    </aside>
  );
});
