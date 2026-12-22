import { memo } from 'react';
import { markStockLogoFailed, useStockLogoUrl } from '../lib/useStockLogos';

export type StockLogoSize = 'sm' | 'md' | 'lg';

export interface StockLogoProps {
  symbol: string | null | undefined;
  size?: StockLogoSize;
  eager?: boolean;
  fetchPriority?: 'high' | 'low' | 'auto';
  className?: string;
}

const SIZE_PX: Record<StockLogoSize, number> = {
  sm: 22,
  md: 24,
  lg: 28,
};

export const StockLogo = memo(function StockLogo({
  symbol,
  size = 'sm',
  eager = false,
  fetchPriority,
  className,
}: StockLogoProps) {
  const url = useStockLogoUrl(symbol);
  if (!symbol || !url) return null;

  const px = SIZE_PX[size];
  const rootClassName = `stock-logo-chip is-${size}${className ? ` ${className}` : ''}`;

  return (
    <span className={rootClassName} aria-hidden="true">
      <img
        src={url}
        alt=""
        width={px}
        height={px}
        loading={eager ? undefined : 'lazy'}
        fetchPriority={fetchPriority}
        decoding="async"
        className="stock-logo-img"
        onError={() => markStockLogoFailed(symbol)}
      />
    </span>
  );
});
