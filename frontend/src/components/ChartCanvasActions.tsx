import { Bookmark, Send, ThumbsDown, ThumbsUp } from 'lucide-react';

export interface ChartCanvasActionsProps {
  symbol: string;
  liked: boolean;
  disliked: boolean;
  watchlisted: boolean;
  feedbackBusy?: boolean;
  watchlistBusy?: boolean;
  disabled?: boolean;
  className?: string;
  onLike: () => void;
  onDislike: () => void;
  onToggleWatchlist: () => void;
  onShare: () => void;
}

export function ChartCanvasActions({
  symbol,
  liked,
  disliked,
  watchlisted,
  feedbackBusy = false,
  watchlistBusy = false,
  disabled = false,
  className,
  onLike,
  onDislike,
  onToggleWatchlist,
  onShare,
}: ChartCanvasActionsProps) {
  return (
    <div
      className={`chart-canvas-actions${className ? ` ${className}` : ''}`}
      role="group"
      aria-label={`${symbol} chart actions`}
      onPointerDown={(e) => e.stopPropagation()}
      onTouchStart={(e) => e.stopPropagation()}
      onDoubleClick={(e) => e.stopPropagation()}
    >
      <button
        type="button"
        className="canvas-action-btn is-like"
        aria-pressed={liked}
        aria-label={`Like ${symbol}`}
        title={liked ? `Liked ${symbol}` : `Like ${symbol}`}
        disabled={disabled || feedbackBusy}
        onClick={onLike}
      >
        <ThumbsUp
          size={19}
          strokeWidth={1.85}
          aria-hidden="true"
          fill={liked ? 'currentColor' : 'none'}
        />
      </button>

      <button
        type="button"
        className="canvas-action-btn is-dislike"
        aria-pressed={disliked}
        aria-label={`Dislike ${symbol}`}
        title={disliked ? `Disliked ${symbol}` : `Dislike ${symbol}`}
        disabled={disabled || feedbackBusy}
        onClick={onDislike}
      >
        <ThumbsDown
          size={19}
          strokeWidth={1.85}
          aria-hidden="true"
          fill={disliked ? 'currentColor' : 'none'}
        />
      </button>

      <span className="canvas-actions-divider" aria-hidden="true" />

      <button
        type="button"
        className="canvas-action-btn is-watchlist"
        aria-pressed={watchlisted}
        aria-label={`Watchlist ${symbol}`}
        title={watchlisted ? `Remove ${symbol} from Watchlist` : `Add ${symbol} to Watchlist`}
        disabled={disabled || watchlistBusy}
        onClick={onToggleWatchlist}
      >
        <Bookmark
          size={19}
          strokeWidth={1.85}
          aria-hidden="true"
          fill={watchlisted ? 'currentColor' : 'none'}
        />
      </button>

      <button
        type="button"
        className="canvas-action-btn is-share"
        aria-label={`Share ${symbol} chart`}
        title={`Share ${symbol} chart link`}
        disabled={disabled}
        onClick={onShare}
      >
        <Send size={18} strokeWidth={1.85} aria-hidden="true" />
      </button>
    </div>
  );
}
