import { useEffect, useState, useSyncExternalStore } from 'react';
import { ArrowUpRight, Trash2 } from 'lucide-react';
import { api } from '../api/client';
import { format52wProximity, formatPct, formatPrice, formatTimestamp } from '../lib/format';
import type { ResolvedTheme } from '../lib/theme';
import type {
  CandleBar,
  MiniIndicatorSeries,
  UniverseItem,
  WatchlistItem,
} from '../types/api';
import { MiniCandleChart } from './MiniCandleChart';

const MINI_CANDLE_BARS = 65;
const EMPTY_INDICATORS: MiniIndicatorSeries[] = [];
const WATCHLIST_CANDLES_CACHE = new Map<string, CandleBar[]>();
let watchlistCandlesCacheEpoch = 0;
const watchlistCandlesCacheListeners = new Set<() => void>();

function subscribeWatchlistCandlesCache(listener: () => void): () => void {
  watchlistCandlesCacheListeners.add(listener);
  return () => {
    watchlistCandlesCacheListeners.delete(listener);
  };
}

function getWatchlistCandlesCacheEpoch(): number {
  return watchlistCandlesCacheEpoch;
}

// eslint-disable-next-line react-refresh/only-export-components
export function clearWatchlistCandlesCache(): void {
  WATCHLIST_CANDLES_CACHE.clear();
  watchlistCandlesCacheEpoch += 1;
  for (const listener of watchlistCandlesCacheListeners) {
    listener();
  }
}

function getCandleCacheKey(symbol: string, timeframe: WatchlistItem['timeframe']): string {
  return `${symbol}:${timeframe}`;
}

export interface WatchlistViewProps {
  isActive: boolean;
  items: WatchlistItem[];
  loading: boolean;
  universeBySymbol: ReadonlyMap<string, UniverseItem>;
  theme: ResolvedTheme;
  pendingWatchlistSymbol: string | null;
  onRemoveSymbol: (symbol: string) => Promise<void> | void;
  onOpenChart: (item: WatchlistItem) => void;
  onGoToFeed: () => void;
  onGoToChart: () => void;
}

interface WatchlistCardProps {
  isActive: boolean;
  item: WatchlistItem;
  liveMeta: UniverseItem | undefined;
  theme: ResolvedTheme;
  isRemoving: boolean;
  onRemoveSymbol: (symbol: string) => Promise<void> | void;
  onOpenChart: (item: WatchlistItem) => void;
}

function WatchlistCard({
  isActive,
  item,
  liveMeta,
  theme,
  isRemoving,
  onRemoveSymbol,
  onOpenChart,
}: WatchlistCardProps) {
  const cacheKey = getCandleCacheKey(item.symbol, item.timeframe);
  const cacheEpoch = useSyncExternalStore(
    subscribeWatchlistCandlesCache,
    getWatchlistCandlesCacheEpoch,
    getWatchlistCandlesCacheEpoch,
  );
  const [loaded, setLoaded] = useState<{
    key: string;
    epoch: number;
    candles: CandleBar[];
  } | null>(() => {
    const cached = WATCHLIST_CANDLES_CACHE.get(cacheKey);
    return cached ? { key: cacheKey, epoch: watchlistCandlesCacheEpoch, candles: cached } : null;
  });

  const candles =
    WATCHLIST_CANDLES_CACHE.get(cacheKey) ??
    (loaded?.key === cacheKey && loaded.epoch === cacheEpoch ? loaded.candles : null);

  useEffect(() => {
    if (!isActive || WATCHLIST_CANDLES_CACHE.has(cacheKey)) {
      return;
    }

    const controller = new AbortController();
    const requestEpoch = cacheEpoch;

    api
      .getChart(item.symbol, item.timeframe, [], MINI_CANDLE_BARS, controller.signal)
      .then((res) => {
        if (controller.signal.aborted || requestEpoch !== watchlistCandlesCacheEpoch) return;
        const bars = res.candles.slice(-MINI_CANDLE_BARS);
        WATCHLIST_CANDLES_CACHE.set(cacheKey, bars);
        setLoaded({ key: cacheKey, epoch: requestEpoch, candles: bars });
      })
      .catch(() => {
        if (controller.signal.aborted || requestEpoch !== watchlistCandlesCacheEpoch) return;
        setLoaded({ key: cacheKey, epoch: requestEpoch, candles: [] });
      });

    return () => {
      controller.abort();
    };
  }, [isActive, item.symbol, item.timeframe, cacheKey, cacheEpoch]);

  const displayName = liveMeta?.name || item.name || item.symbol;
  const displaySector = liveMeta?.sector || item.sector;
  const displayClose = liveMeta?.last_close ?? item.last_close;
  const displayChangePct = liveMeta?.change_pct ?? item.change_pct;
  const isUp = displayChangePct >= 0;

  return (
    <article className="feed-card" data-symbol={item.symbol}>
      <div className="feed-card-signal">
        <span className="watchlist-badge">Watchlisted</span>
        <span className="num text-muted">
          {item.timeframe}
          {liveMeta ? ` · ${format52wProximity(liveMeta.near_52w_high_pct)}` : ''}
        </span>
      </div>

      <div className="feed-card-header">
        <button
          type="button"
          className="setup-open-btn"
          title={`Open ${item.symbol} chart`}
          onClick={() => onOpenChart(item)}
        >
          <span className="setup-symbol">{item.symbol}</span>
          <span className="setup-sector">
            {displaySector ? `${displayName} · ${displaySector}` : displayName}
          </span>
        </button>

        <div className="setup-price-block">
          <span className="mono" style={{ fontSize: 'var(--text-body)' }}>
            {formatPrice(displayClose)}
          </span>
          <span
            className={`mono ${isUp ? 'text-bull' : 'text-bear'}`}
            style={{ fontSize: 'var(--text-sm)' }}
          >
            {formatPct(displayChangePct)}
          </span>
        </div>
      </div>

      {candles === null ? (
        <div className="skeleton-chart" style={{ blockSize: '104px' }} aria-hidden="true" />
      ) : (
        <button
          type="button"
          className="mini-chart-frame"
          aria-label={`Open ${item.symbol} chart`}
          title={`Open ${item.symbol} chart`}
          onClick={() => onOpenChart(item)}
        >
          <MiniCandleChart
            symbol={item.symbol}
            candles={candles}
            indicators={EMPTY_INDICATORS}
            theme={theme}
            height={104}
          />
        </button>
      )}

      <div className="reason-line">
        <span>Added {formatTimestamp(item.created_at)}</span>
      </div>

      <div className="feed-card-footer">
        <button
          type="button"
          className="btn-subtle"
          title={`Open ${item.symbol} chart`}
          onClick={() => onOpenChart(item)}
        >
          <span>Open chart</span>
          <ArrowUpRight size={14} aria-hidden="true" />
        </button>

        <button
          type="button"
          className="btn-subtle"
          aria-label={`Remove ${item.symbol} from watchlist`}
          title={`Remove ${item.symbol} from watchlist`}
          disabled={isRemoving}
          onClick={() => void onRemoveSymbol(item.symbol)}
        >
          <Trash2 size={14} aria-hidden="true" />
          <span>{isRemoving ? 'Removing' : 'Remove'}</span>
        </button>
      </div>
    </article>
  );
}

export function WatchlistView({
  isActive,
  items,
  loading,
  universeBySymbol,
  theme,
  pendingWatchlistSymbol,
  onRemoveSymbol,
  onOpenChart,
  onGoToFeed,
  onGoToChart,
}: WatchlistViewProps) {
  return (
    <div className="page-container">
      <div className="view-header">
        <div className="view-title-block">
          <h1 className="view-title">Watchlist</h1>
          <p className="view-subtitle">
            Stocks you saved from the Feed or Chart workspace to track here.
          </p>
        </div>

        {!loading && items.length > 0 && (
          <div className="view-controls">
            <span className="num text-muted" style={{ fontSize: 'var(--text-sm)' }}>
              {items.length} {items.length === 1 ? 'stock' : 'stocks'}
            </span>
          </div>
        )}
      </div>

      {loading && items.length === 0 && (
        <div className="card-grid" role="progressbar" aria-label="Loading watchlist">
          {[0, 1, 2].map((idx) => (
            <div key={idx} className="feed-card">
              <div className="skeleton-bar" style={{ inlineSize: '48%' }} />
              <div className="skeleton-chart" style={{ blockSize: '104px' }} />
              <div className="skeleton-bar" style={{ inlineSize: '64%' }} />
            </div>
          ))}
        </div>
      )}

      {!loading && items.length === 0 && (
        <div className="empty-state">
          <h2 className="section-heading">No watchlisted stocks yet</h2>
          <p>
            Save stocks you want to follow so you can track their latest prices and recent
            candlestick trends in one place.
          </p>
          <ol className="empty-steps">
            <li>Browse setups in the Feed or search any symbol in the Chart workspace.</li>
            <li>Tap the watchlist bookmark icon to save a stock here.</li>
            <li>Return anytime to review price action or open the full interactive chart.</li>
          </ol>
          <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: '8px' }}>
            <button type="button" className="btn-primary" onClick={onGoToFeed}>
              Browse Feed
            </button>
            <button type="button" className="btn-subtle" onClick={onGoToChart}>
              Open chart
            </button>
          </div>
        </div>
      )}

      {items.length > 0 && (
        <div className="card-grid">
          {items.map((item) => {
            const cacheKey = getCandleCacheKey(item.symbol, item.timeframe);
            return (
              <WatchlistCard
                key={cacheKey}
                isActive={isActive}
                item={item}
                liveMeta={universeBySymbol.get(item.symbol)}
                theme={theme}
                isRemoving={pendingWatchlistSymbol === item.symbol}
                onRemoveSymbol={onRemoveSymbol}
                onOpenChart={onOpenChart}
              />
            );
          })}
        </div>
      )}
    </div>
  );
}
