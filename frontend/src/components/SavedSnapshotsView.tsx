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

type VerdictFilter = 'all' | 'like' | 'dislike';

export function SavedSnapshotsView({
  snapshots,
  loading,
  theme,
  onDeleteSnapshot,
  onOpenLiveChart,
  onGoToChart,
}: SavedSnapshotsViewProps) {
  const [filter, setFilter] = useState<VerdictFilter>('all');
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const likesCount = useMemo(
    () => snapshots.filter((s) => s.action === 'like').length,
    [snapshots],
  );
  const dislikesCount = snapshots.length - likesCount;

  const filtered = useMemo(() => {
    if (filter === 'all') return snapshots;
    return snapshots.filter((s) => s.action === filter);
  }, [snapshots, filter]);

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
          <h1 className="view-title">Saved snapshots</h1>
          <p className="view-subtitle">
            Every chart you rated is stored as a frozen snapshot of its candles and active
            indicators at that exact moment.
          </p>
        </div>

        <div className="view-controls">
          <div className="segmented" role="group" aria-label="Snapshot rating filter">
            {(
              [
                ['all', `All (${snapshots.length})`],
                ['like', `Liked (${likesCount})`],
                ['dislike', `Disliked (${dislikesCount})`],
              ] as const
            ).map(([value, label]) => (
              <button
                key={value}
                type="button"
                className="segmented-item"
                aria-pressed={filter === value}
                onClick={() => setFilter(value)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {loading && snapshots.length === 0 && (
        <div className="card-grid" role="progressbar" aria-label="Loading saved snapshots">
          {[0, 1, 2].map((idx) => (
            <div key={idx} className="feed-card">
              <div className="skeleton-bar" style={{ inlineSize: '48%' }} />
              <div className="skeleton-chart" style={{ blockSize: '104px' }} />
              <div className="skeleton-bar" style={{ inlineSize: '64%' }} />
            </div>
          ))}
        </div>
      )}

      {!loading && snapshots.length === 0 && (
        <div className="empty-state">
          <h2 className="section-heading">No remembered charts yet</h2>
          <p>
            When you rate a chart, NiftyPulse freezes the exact candles and active indicators so the
            preference engine learns chart structure rather than ticker names.
          </p>
          <ol className="empty-steps">
            <li>Open NIFTY 50 or search any Nifty 500 stock on the Chart tab.</li>
            <li>Click Like or Dislike on the main chart or any Similar setups card.</li>
            <li>Return here anytime to review frozen snapshots or compare against live prices.</li>
          </ol>
          <button type="button" className="btn-primary" onClick={onGoToChart}>
            Open chart workspace
          </button>
        </div>
      )}

      {!loading && snapshots.length > 0 && filtered.length === 0 && (
        <div className="empty-state">
          <h2 className="section-heading">No snapshots match this filter</h2>
          <p>Choose All to see every chart snapshot you have rated.</p>
          <button type="button" className="btn-subtle" onClick={() => setFilter('all')}>
            Show all snapshots
          </button>
        </div>
      )}

      {filtered.length > 0 && (
        <div className="card-grid">
          {filtered.map((snap) => {
            const isUp = snap.change_pct >= 0;
            const indText =
              snap.active_indicators.length > 0
                ? snap.active_indicators.map((i) => getIndicatorLabel(i)).join(', ')
                : 'Standard candlesticks';

            return (
              <article key={snap.id} className="feed-card">
                <div className="feed-card-signal">
                  <span className={`snapshot-verdict ${snap.action}`}>
                    {snap.action === 'like' ? 'Liked setup' : 'Disliked setup'}
                  </span>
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
