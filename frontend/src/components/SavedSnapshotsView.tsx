import { useMemo, useState } from 'react';
import { ArrowUpRight, Trash2 } from 'lucide-react';
import type { FeedbackSnapshot } from '../types/api';
import type { ResolvedTheme } from '../lib/theme';
import { formatDateShort, formatPct, formatPrice, formatTimestamp } from '../lib/format';
import { getIndicatorLabel } from '../lib/indicators';
import { MiniCandleChart } from './MiniCandleChart';

interface SavedSnapshotsViewProps {
  snapshots: FeedbackSnapshot[];
  loading: boolean;
  theme: ResolvedTheme;
  onDeleteSnapshot: (id: string) => Promise<void>;
  onOpenLiveChart: (snapshot: FeedbackSnapshot) => void;
  onGoToChart: () => void;
}

export function SavedSnapshotsView({
  snapshots,
  loading,
  theme,
  onDeleteSnapshot,
  onOpenLiveChart,
  onGoToChart,
}: SavedSnapshotsViewProps) {
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const likedSnapshots = useMemo(
    () => snapshots.filter((s) => s.action === 'like'),
    [snapshots],
  );

  const handleDelete = async (id: string) => {
    setDeletingId(id);
    try {
      await onDeleteSnapshot(id);
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <div className="page-container">
      <div className="view-header">
        <div className="view-title-block">
          <h1 className="view-title">Saved</h1>
          <p className="view-subtitle">
            Every chart you liked is stored as a frozen snapshot of its candles and active
            indicators at that exact moment.
          </p>
        </div>

        {!loading && likedSnapshots.length > 0 && (
          <div className="view-controls">
            <span className="num text-muted" style={{ fontSize: 'var(--text-sm)' }}>
              {likedSnapshots.length}{' '}
              {likedSnapshots.length === 1 ? 'liked chart' : 'liked charts'}
            </span>
          </div>
        )}
      </div>

      {loading && likedSnapshots.length === 0 && (
        <div className="card-grid" role="progressbar" aria-label="Loading liked charts">
          {[0, 1, 2].map((idx) => (
            <div key={idx} className="feed-card">
              <div className="skeleton-bar" style={{ inlineSize: '48%' }} />
              <div className="skeleton-chart" style={{ blockSize: '104px' }} />
              <div className="skeleton-bar" style={{ inlineSize: '64%' }} />
            </div>
          ))}
        </div>
      )}

      {!loading && likedSnapshots.length === 0 && (
        <div className="empty-state">
          <h2 className="section-heading">No liked charts yet</h2>
          <p>
            When you like a chart, NiftyPulse saves a frozen snapshot of its candles and active
            indicators so you can revisit setups you liked and compare them against live prices.
          </p>
          <ol className="empty-steps">
            <li>Open NIFTY 50 or search any Nifty 500 stock on the Chart tab.</li>
            <li>Click Like on the main chart, any Similar setups card, or in the Feed.</li>
            <li>Return here anytime to review your liked snapshots or open their live charts.</li>
          </ol>
          <button type="button" className="btn-primary" onClick={onGoToChart}>
            Open chart workspace
          </button>
        </div>
      )}

      {likedSnapshots.length > 0 && (
        <div className="card-grid">
          {likedSnapshots.map((snap) => {
            const isUp = snap.change_pct >= 0;
            const indText =
              snap.active_indicators.length > 0
                ? snap.active_indicators.map((i) => getIndicatorLabel(i)).join(', ')
                : 'Standard candlesticks';

            return (
              <article key={snap.id} className="feed-card">
                <div className="feed-card-signal">
                  <span className="snapshot-verdict like">Liked setup</span>
                  <span className="num text-muted">
                    {snap.timeframe} · Snapshot {formatDateShort(snap.window_end)}
                  </span>
                </div>

                <div className="feed-card-header">
                  <div className="setup-open-btn">
                    <span className="setup-symbol">{snap.symbol}</span>
                    <span className="setup-sector">
                      {snap.name} · {snap.sector}
                    </span>
                  </div>

                  <div className="setup-price-block">
                    <span className="mono" style={{ fontSize: 'var(--text-body)' }}>
                      {formatPrice(snap.last_close)}
                    </span>
                    <span
                      className={`mono ${isUp ? 'text-bull' : 'text-bear'}`}
                      style={{ fontSize: 'var(--text-sm)' }}
                    >
                      {formatPct(snap.change_pct)}
                    </span>
                  </div>
                </div>

                <div className="mini-chart-frame">
                  <MiniCandleChart
                    symbol={`${snap.symbol} frozen snapshot`}
                    candles={snap.ohlcv_snapshot}
                    indicators={snap.indicator_snapshot}
                    theme={theme}
                    height={104}
                  />
                </div>

                <div className="reason-line">
                  <span className="reason-item">{indText}</span>
                  <span>· Saved {formatTimestamp(snap.created_at)}</span>
                </div>

                <div className="feed-card-footer">
                  <button
                    type="button"
                    className="btn-subtle"
                    title={`Open live ${snap.symbol} chart with these indicators`}
                    onClick={() => onOpenLiveChart(snap)}
                  >
                    <span>Open live chart</span>
                    <ArrowUpRight size={14} aria-hidden="true" />
                  </button>

                  <button
                    type="button"
                    className="btn-subtle"
                    aria-label={`Delete snapshot for ${snap.symbol}`}
                    title={`Remove ${snap.symbol} snapshot from your taste profile`}
                    disabled={deletingId === snap.id}
                    onClick={() => void handleDelete(snap.id)}
                  >
                    <Trash2 size={14} aria-hidden="true" />
                    <span>{deletingId === snap.id ? 'Removing' : 'Delete'}</span>
                  </button>
                </div>
              </article>
            );
          })}
        </div>
      )}
    </div>
  );
}
