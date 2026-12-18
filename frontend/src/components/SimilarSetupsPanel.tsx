import { RefreshCw, ThumbsDown, ThumbsUp } from 'lucide-react';
import type { FeedbackAction, SimilarMatch, SimilarResponse } from '../types/api';
import type { ResolvedTheme } from '../lib/theme';
import { formatPct, formatPrice, formatScore } from '../lib/format';
import { MiniCandleChart } from './MiniCandleChart';

interface SimilarSetupsPanelProps {
  querySymbol: string;
  data: SimilarResponse | null;
  loading: boolean;
  error: string | null;
  theme: ResolvedTheme;
  onRefresh: () => void;
  onSelectSymbol: (symbol: string) => void;
  onFeedback: (match: SimilarMatch, action: FeedbackAction) => void;
  pendingFeedbackKey: string | null;
}

export function SimilarSetupsPanel({
  querySymbol,
  data,
  loading,
  error,
  theme,
  onRefresh,
  onSelectSymbol,
  onFeedback,
  pendingFeedbackKey,
}: SimilarSetupsPanelProps) {
  return (
    <aside className="similar-rail" aria-label="Similar setups">
      <div className="rail-header">
        <div className="rail-title-row">
          <h2 className="section-heading">Similar setups</h2>
          <button
            type="button"
            className="btn-subtle"
            onClick={onRefresh}
            disabled={loading}
            aria-label="Refresh similar setups"
            title="Rescan Nifty 500 for charts similar to the active setup"
          >
            <RefreshCw size={14} aria-hidden="true" />
            <span>{loading ? 'Scanning' : 'Refresh'}</span>
          </button>
        </div>
      </div>

      {error && (
        <div style={{ padding: '12px 16px' }}>
          <div className="error-banner" role="alert">
            <span>{error}</span>
            <button type="button" className="btn-subtle" onClick={onRefresh}>
              Retry
            </button>
          </div>
        </div>
      )}

      <div className="similar-list">
        {loading && !data && (
          <div aria-label="Loading similar setups" role="progressbar">
            {[0, 1, 2, 3].map((idx) => (
              <div key={idx} className="skeleton-card">
                <div style={{ display: 'flex', justifyContent: 'space-between', gap: '12px' }}>
                  <div className="skeleton-bar" style={{ inlineSize: '46%' }} />
                  <div className="skeleton-bar" style={{ inlineSize: '24%' }} />
                </div>
                <div className="skeleton-chart" />
                <div className="skeleton-bar" style={{ inlineSize: '72%' }} />
              </div>
            ))}
          </div>
        )}

        {data && data.matches.length === 0 && !loading && (
          <div style={{ padding: '24px 20px', color: 'var(--text-muted)' }}>
            No similar setups returned for {querySymbol} on {data.query_timeframe}. Try switching
            timeframe or refreshing the scan.
          </div>
        )}

        {data?.matches.map((match) => {
          const isUp = match.change_pct >= 0;
          const liked = match.current_feedback?.action === 'like';
          const disliked = match.current_feedback?.action === 'dislike';
          const busy = pendingFeedbackKey === `${match.symbol}:${match.timeframe}`;

          return (
            <article key={`${match.symbol}-${match.window_end}`} className="setup-row">
              <div className="setup-row-top">
                <button
                  type="button"
                  className="setup-open-btn"
                  title={`Open ${match.symbol} on the main chart`}
                  onClick={() => onSelectSymbol(match.symbol)}
                >
                  <span className="setup-symbol-line">
                    <span className="setup-symbol">{match.symbol}</span>
                    <span className={`match-score${match.is_fallback ? ' is-fallback' : ''}`}>
                      {formatScore(match.similarity_score)} match
                    </span>
                  </span>
                  <span className="setup-sector">
                    {match.asset_type === 'index' ? 'Benchmark index' : match.sector}
                  </span>
                </button>

                <div className="setup-price-block">
                  <span className="mono" style={{ fontSize: 'var(--text-body)' }}>
                    {formatPrice(match.last_close)}
                  </span>
                  <span
                    className={`mono ${isUp ? 'text-bull' : 'text-bear'}`}
                    style={{ fontSize: 'var(--text-sm)' }}
                  >
                    {formatPct(match.change_pct)}
                  </span>
                </div>
              </div>

              <button
                type="button"
                className="mini-chart-frame"
                aria-label={`Open ${match.symbol} on main chart`}
                title={`Click to open ${match.symbol} on the main chart`}
                onClick={() => onSelectSymbol(match.symbol)}
              >
                <MiniCandleChart
                  symbol={match.symbol}
                  candles={match.mini_candles}
                  indicators={match.mini_indicators}
                  theme={theme}
                  height={86}
                />
              </button>

              <div className="setup-footer">
                <div className="setup-actions">
                  <button
                    type="button"
                    className="feedback-btn compact like"
                    aria-pressed={liked}
                    aria-label={`Like ${match.symbol}`}
                    title={`Like ${match.symbol} setup to train Feed`}
                    disabled={busy}
                    onClick={() => onFeedback(match, 'like')}
                  >
                    <ThumbsUp
                      size={13}
                      strokeWidth={1.85}
                      aria-hidden="true"
                      fill={liked ? 'currentColor' : 'none'}
                    />
                  </button>
                  <button
                    type="button"
                    className="feedback-btn compact dislike"
                    aria-pressed={disliked}
                    aria-label={`Dislike ${match.symbol}`}
                    title={`Dislike ${match.symbol} setup to refine Feed`}
                    disabled={busy}
                    onClick={() => onFeedback(match, 'dislike')}
                  >
                    <ThumbsDown
                      size={13}
                      strokeWidth={1.85}
                      aria-hidden="true"
                      fill={disliked ? 'currentColor' : 'none'}
                    />
                  </button>
                </div>
              </div>
            </article>
          );
        })}
      </div>
    </aside>
  );
}
