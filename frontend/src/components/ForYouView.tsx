import { useMemo, useState } from 'react';
import { ArrowUpRight, Compass, RefreshCw, ThumbsDown, ThumbsUp } from 'lucide-react';
import type {
  FeedbackAction,
  ForYouItem,
  ForYouMode,
  ForYouResponse,
  Timeframe,
} from '../types/api';
import type { ResolvedTheme } from '../lib/theme';
import { format52wProximity, formatPct, formatPrice, formatScore } from '../lib/format';
import { MiniCandleChart } from './MiniCandleChart';

interface ForYouViewProps {
  data: ForYouResponse | null;
  loading: boolean;
  error: string | null;
  timeframe: Timeframe;
  mode: ForYouMode;
  theme: ResolvedTheme;
  onChangeTimeframe: (tf: Timeframe) => void;
  onChangeMode: (mode: ForYouMode) => void;
  onRefresh: () => void;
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

export function ForYouView({
  data,
  loading,
  error,
  timeframe,
  mode,
  theme,
  onChangeTimeframe,
  onChangeMode,
  onRefresh,
  onOpenAndFindSimilar,
  onFeedback,
  pendingFeedbackKey,
}: ForYouViewProps) {
  const [selectedClusterId, setSelectedClusterId] = useState<string | null>(null);
  const [showAllFactors, setShowAllFactors] = useState(false);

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

  const visibleItems = useMemo(() => {
    const items = data?.items ?? [];
    if (!selectedClusterId) return items;
    return items.filter((item) => item.cluster_id === selectedClusterId);
  }, [data, selectedClusterId]);

  return (
    <div className="page-container">
      <div className="view-header">
        <div className="view-title-block">
          <h1 className="view-title">For You</h1>
          <p className="view-subtitle">
            Personalized chart setups across Nifty 500 ranked by your saved visual structure
            preferences and active exploration probes.
          </p>
        </div>

        <div className="view-controls">
          <div className="segmented" role="group" aria-label="Recommendation filter">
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
                onClick={() => {
                  setSelectedClusterId(null);
                  onChangeMode(value);
                }}
              >
                {label}
              </button>
            ))}
          </div>

          <div className="segmented" role="group" aria-label="For You timeframe">
            {(['1H', '1D', '1W'] as const).map((tf) => (
              <button
                key={tf}
                type="button"
                className="segmented-item num"
                aria-pressed={timeframe === tf}
                onClick={() => onChangeTimeframe(tf)}
              >
                {tf}
              </button>
            ))}
          </div>

          <button
            type="button"
            className="btn-subtle"
            onClick={onRefresh}
            disabled={loading}
            title="Recompute personalized rankings across Nifty 500"
          >
            <RefreshCw size={14} aria-hidden="true" />
            <span>{loading ? 'Updating' : 'Refresh'}</span>
          </button>
        </div>
      </div>

      {/* Taste Profile Strip */}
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
                    All styles ({data?.items.length ?? 0})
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
          </div>
        </section>
      )}

      {error && (
        <div className="error-banner" role="alert">
          <span>{error}</span>
          <button type="button" className="btn-subtle" onClick={onRefresh}>
            Retry
          </button>
        </div>
      )}

      {loading && !data && (
        <div className="card-grid" role="progressbar" aria-label="Loading personalized recommendations">
          {[0, 1, 2, 3, 4, 5].map((idx) => (
            <div key={idx} className="feed-card">
              <div className="skeleton-bar" style={{ inlineSize: '55%' }} />
              <div className="skeleton-chart" style={{ blockSize: '104px' }} />
              <div className="skeleton-bar" style={{ inlineSize: '82%' }} />
              <div className="skeleton-bar" style={{ inlineSize: '44%' }} />
            </div>
          ))}
        </div>
      )}

      {!loading && data && visibleItems.length === 0 && (
        <div className="empty-state">
          <h2 className="section-heading">No setups match this filter</h2>
          <p>Switch to All styles or another mode to browse available Nifty 500 setups.</p>
          {selectedClusterId && (
            <button
              type="button"
              className="btn-subtle"
              onClick={() => setSelectedClusterId(null)}
            >
              Show all styles
            </button>
          )}
        </div>
      )}

      {visibleItems.length > 0 && (
        <div className="card-grid">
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
              >
                <div className="feed-card-signal">
                  {isExplore ? (
                    <span
                      className="signal-explore"
                      style={{ display: 'inline-flex', alignItems: 'flex-start', gap: '6px' }}
                    >
                      <Compass size={14} aria-hidden="true" style={{ flexShrink: 0, marginBlockStart: '3px' }} />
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

                <button
                  type="button"
                  className="mini-chart-frame"
                  aria-label={`Open ${item.symbol} and find similar setups`}
                  title={`Click to open ${item.symbol} on the main chart`}
                  onClick={() => onOpenAndFindSimilar(item)}
                >
                  <MiniCandleChart
                    symbol={item.symbol}
                    candles={item.mini_candles}
                    indicators={item.mini_indicators}
                    theme={theme}
                    height={104}
                  />
                </button>

                <p className="feed-explanation">{item.explanation}</p>

                <div className="reason-line">
                  <span className="num">{format52wProximity(item.near_52w_high_pct)}</span>
                  {item.reasons.slice(0, 3).map((reason) => (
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
                    <span>Open and find similar</span>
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
                      <span>Like</span>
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
                    </button>
                  </div>
                </div>
              </article>
            );
          })}
        </div>
      )}
    </div>
  );
}
