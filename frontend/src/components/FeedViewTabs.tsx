import { useRef, type KeyboardEvent } from 'react';

export type FeedViewMode = 'technical' | 'fundamental';

export interface FeedViewTabsProps {
  value: FeedViewMode;
  onChange: (next: FeedViewMode) => void;
  compact?: boolean;
  className?: string;
  onInteract?: () => void;
  onPrefetchFundamental?: () => void;
}

export function FeedViewTabs({
  value,
  onChange,
  compact = false,
  className,
  onInteract,
  onPrefetchFundamental,
}: FeedViewTabsProps) {
  const technicalRef = useRef<HTMLButtonElement | null>(null);
  const fundamentalRef = useRef<HTMLButtonElement | null>(null);

  const handleSelect = (next: FeedViewMode) => {
    onInteract?.();
    if (next !== value) {
      onChange(next);
    }
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    let next: FeedViewMode | null = null;

    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
      next = value === 'technical' ? 'fundamental' : 'technical';
    } else if (e.key === 'Home') {
      next = 'technical';
    } else if (e.key === 'End') {
      next = 'fundamental';
    }

    if (!next) return;

    e.preventDefault();
    onInteract?.();
    if (next !== value) {
      onChange(next);
    }
    const targetRef = next === 'technical' ? technicalRef : fundamentalRef;
    targetRef.current?.focus();
  };

  const rootClassName = [
    'feed-view-tabs',
    compact ? 'is-compact' : '',
    className ?? '',
  ]
    .filter(Boolean)
    .join(' ');

  return (
    <div
      className={rootClassName}
      role="tablist"
      aria-label="Feed view"
      onKeyDown={handleKeyDown}
    >
      <button
        ref={technicalRef}
        id="feed-tab-technical"
        type="button"
        role="tab"
        className="feed-view-tab"
        data-label="Technical"
        aria-selected={value === 'technical'}
        tabIndex={value === 'technical' ? 0 : -1}
        onClick={() => handleSelect('technical')}
      >
        Technical
      </button>

      <button
        ref={fundamentalRef}
        id="feed-tab-fundamental"
        type="button"
        role="tab"
        className="feed-view-tab"
        data-label="Fundamental"
        aria-selected={value === 'fundamental'}
        tabIndex={value === 'fundamental' ? 0 : -1}
        onPointerEnter={onPrefetchFundamental}
        onFocus={onPrefetchFundamental}
        onClick={() => handleSelect('fundamental')}
      >
        Fundamental
      </button>
    </div>
  );
}
