import { useId } from 'react';

interface BrandLogoProps {
  compact?: boolean;
}

export function BrandLogo({ compact = false }: BrandLogoProps) {
  const uid = useId().replace(/[^a-zA-Z0-9_-]/g, '');
  const gradId = `np-pulse-grad-${uid}`;

  return (
    <span className={`brand-lockup${compact ? ' is-compact' : ''}`}>
      <svg
        className="brand-emblem"
        width="28"
        height="28"
        viewBox="0 0 32 32"
        fill="none"
        aria-hidden="true"
      >
        <defs>
          <linearGradient id={gradId} x1="8" y1="23" x2="24" y2="9" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#edf3fa" />
            <stop offset="52%" stopColor="#c7ddf0" />
            <stop offset="100%" stopColor="#52cfa0" />
          </linearGradient>
        </defs>
        <rect
          className="brand-emblem-bg"
          x="1"
          y="1"
          width="30"
          height="30"
          rx="8.5"
        />
        <path
          d="M8.5 22.5V12.2L15.6 20.4L23.5 9.6"
          stroke={`url(#${gradId})`}
          strokeWidth="2.75"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
        <circle cx="23.5" cy="9.6" r="4.1" fill="#52cfa0" opacity="0.22" />
        <circle cx="23.5" cy="9.6" r="2.1" fill="#63e0b0" />
      </svg>

      <span className="brand-wordmark">
        <span className="brand-word-nifty">Nifty</span>
        <span className="brand-word-pulse">Pulse</span>
      </span>
    </span>
  );
}
