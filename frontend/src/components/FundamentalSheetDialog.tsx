import { Fragment, useEffect, useId, useRef, type ReactNode } from 'react';
import { ArrowUpRight, Globe, X } from 'lucide-react';
import type { FundamentalRecord } from '../types/api';
import {
  format52wProximity,
  formatAsOfDate,
  formatInrCurrency,
  formatPct,
  formatPrice,
} from '../lib/format';
import { buildSubindustryTags, safeWebsiteUrl } from '../lib/fundamentalMetrics';
import { StockLogo } from './StockLogo';

export interface FundamentalSheetDialogProps {
  open: boolean;
  onClose: () => void;
  symbol: string;
  name: string;
  sector: string;
  lastClose?: number | null;
  changePct?: number | null;
  high52w?: number | null;
  low52w?: number | null;
  near52wHighPct?: number | null;
  record: FundamentalRecord | null | undefined;
  loading?: boolean;
  onOpenChart?: () => void;
}

function formatWebsiteHost(url: string): string {
  try {
    return new URL(url).hostname.replace(/^www\./i, '');
  } catch {
    return url;
  }
}

export function FundamentalSheetDialog({
  open,
  onClose,
  symbol,
  name,
  sector,
  lastClose,
  changePct,
  high52w,
  low52w,
  near52wHighPct,
  record,
  loading = false,
  onOpenChart,
}: FundamentalSheetDialogProps) {
  const titleId = useId();
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);

  // Sync open prop with native showModal() / close()
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (open) {
      if (!dialog.open) {
        dialog.showModal();
      }
      const rafId = requestAnimationFrame(() => closeBtnRef.current?.focus());
      return () => cancelAnimationFrame(rafId);
    }

    if (dialog.open) {
      dialog.close();
    }
  }, [open]);

  // Safari fallback for closedby="any" light dismiss (Modern Web Guidance)
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog || 'closedBy' in HTMLDialogElement.prototype) return;

    const isOutside = (e: PointerEvent) => {
      const r = dialog.getBoundingClientRect();
      return (
        e.clientX < r.left ||
        e.clientX > r.right ||
        e.clientY < r.top ||
        e.clientY > r.bottom
      );
    };

    let pressedOutside = false;
    const onPointerDown = (e: PointerEvent) => {
      pressedOutside = isOutside(e);
    };
    const onPointerUp = (e: PointerEvent) => {
      if (pressedOutside && isOutside(e)) {
        dialog.close();
      }
      pressedOutside = false;
    };

    dialog.addEventListener('pointerdown', onPointerDown);
    dialog.addEventListener('pointerup', onPointerUp);
    return () => {
      dialog.removeEventListener('pointerdown', onPointerDown);
      dialog.removeEventListener('pointerup', onPointerUp);
    };
  }, []);

  const subindustryTags = buildSubindustryTags(sector, record);
  const summary = record?.summary?.trim() || null;
  const websiteUrl = safeWebsiteUrl(record?.website);
  const websiteHost = websiteUrl ? formatWebsiteHost(websiteUrl) : null;
  const headquarters = record?.headquarters?.trim() || null;

  const hasPrice =
    lastClose !== null && lastClose !== undefined && Number.isFinite(lastClose);
  const hasChange =
    changePct !== null && changePct !== undefined && Number.isFinite(changePct);
  const isUp = (changePct ?? 0) >= 0;

  const has52wLow =
    low52w !== null && low52w !== undefined && Number.isFinite(low52w) && low52w > 0;
  const has52wHigh =
    high52w !== null && high52w !== undefined && Number.isFinite(high52w) && high52w > 0;
  const proximityRaw =
    near52wHighPct !== null && near52wHighPct !== undefined
      ? format52wProximity(near52wHighPct)
      : '--';
  const proximityText = proximityRaw !== '--' ? proximityRaw : null;
  const showRangeBlock = has52wLow || has52wHigh || Boolean(proximityText);

  const rawAsOf = record
    ? formatAsOfDate(record.price_adjusted_date ?? record.updated_at)
    : null;
  const asOfText =
    rawAsOf && rawAsOf !== '--' && rawAsOf !== '—' ? rawAsOf : null;

  const metaItems: Array<{ key: string; node: ReactNode }> = [];
  if (headquarters) {
    metaItems.push({ key: 'hq', node: <span>{headquarters}</span> });
  }
  if (asOfText) {
    metaItems.push({
      key: 'as-of',
      node: <span className="num">As of {asOfText}</span>,
    });
  }

  const renderWebsiteAndMeta = () => {
    if (!websiteUrl && metaItems.length === 0 && !showRangeBlock) return null;

    return (
      <div className="fund-sheet-info-block">
        {websiteUrl && websiteHost && (
          <a
            href={websiteUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="fund-sheet-website-card"
            aria-label={`Visit official website for ${name || symbol} (${websiteHost}) in a new tab`}
          >
            <span className="fund-sheet-website-icon" aria-hidden="true">
              <Globe size={16} />
            </span>
            <span className="fund-sheet-website-copy">
              <span className="fund-sheet-website-eyebrow">Official website</span>
              <span className="fund-sheet-website-host">{websiteHost}</span>
            </span>
            <ArrowUpRight size={15} className="fund-sheet-website-arrow" aria-hidden="true" />
          </a>
        )}

        {metaItems.length > 0 && (
          <div className="fund-meta-row fund-sheet-meta-row">
            {metaItems.map((entry, idx) => (
              <Fragment key={entry.key}>
                {idx > 0 && (
                  <span className="fund-meta-sep" aria-hidden="true">
                    ·
                  </span>
                )}
                {entry.node}
              </Fragment>
            ))}
          </div>
        )}

        {showRangeBlock && (
          <dl className="fund-sheet-range-row">
            {has52wLow && (
              <div className="fund-metric-cell">
                <dt className="fund-metric-label">52W low</dt>
                <dd className="fund-metric-val num">
                  {formatInrCurrency(low52w)}
                </dd>
              </div>
            )}
            {has52wHigh && (
              <div className="fund-metric-cell">
                <dt className="fund-metric-label">52W high</dt>
                <dd className="fund-metric-val num">
                  {formatInrCurrency(high52w)}
                </dd>
              </div>
            )}
            {proximityText && (
              <div className="fund-metric-cell is-proximity">
                <dt className="fund-metric-label">Distance from 52W high</dt>
                <dd className="fund-metric-val num">{proximityText}</dd>
              </div>
            )}
          </dl>
        )}
      </div>
    );
  };

  const renderBodyContent = () => {
    if (loading && !record) {
      return (
        <div
          className="fund-sheet-skeleton"
          role="progressbar"
          aria-label="Loading company overview"
        >
          <div className="fund-skeleton-lines" aria-hidden="true">
            <div className="skeleton-bar" style={{ inlineSize: '94%' }} />
            <div className="skeleton-bar" style={{ inlineSize: '88%' }} />
            <div className="skeleton-bar" style={{ inlineSize: '70%' }} />
          </div>
          <div
            className="skeleton-bar"
            style={{ inlineSize: '100%', blockSize: '46px' }}
            aria-hidden="true"
          />
        </div>
      );
    }

    if (record?.instrument_type === 'etf') {
      return (
        <>
          <div className="fund-empty">
            <p className="fund-empty-title">
              {name || symbol} · {record.sector || sector || 'ETF'}
            </p>
            <p>Exchange-traded fund. Corporate overview does not apply.</p>
          </div>
          {renderWebsiteAndMeta()}
        </>
      );
    }

    if (record?.instrument_type === 'index') {
      return (
        <>
          <div className="fund-empty">
            <p className="fund-empty-title">{name || symbol}</p>
            <p>Benchmark index. Company profiles apply to individual NSE equities.</p>
          </div>
          {renderWebsiteAndMeta()}
        </>
      );
    }

    const hasNoCompanyInfo = !record || (!summary && !websiteUrl && !headquarters);

    if (hasNoCompanyInfo) {
      return (
        <>
          <div className="fund-empty">
            <p>Company overview unavailable for this stock.</p>
          </div>
          {renderWebsiteAndMeta()}
        </>
      );
    }

    return (
      <>
        {summary && (
          <section className="fund-about-box" aria-label="Company Overview">
            <h2 className="fund-compartment-eyebrow">Company Overview</h2>
            <p className="fund-about-text">{summary}</p>
          </section>
        )}

        {renderWebsiteAndMeta()}
      </>
    );
  };

  return (
    <dialog
      ref={dialogRef}
      className="fund-sheet-dialog"
      aria-labelledby={titleId}
      onClose={() => {
        if (dialogRef.current) {
          dialogRef.current.returnValue = '';
        }
        onClose();
      }}
      {...({ closedby: 'any' } as Record<string, string>)}
    >
      <div className="fund-sheet-header">
        <div className="fund-sheet-title-block">
          <h1 id={titleId} className="fund-sheet-title fund-sheet-title-row">
            <span>{symbol || 'Company Overview'}</span>
            {symbol && record?.instrument_type !== 'index' && (
              <StockLogo symbol={symbol} size="md" eager />
            )}
          </h1>
          {(name || hasPrice) && (
            <div className="fund-sheet-subtitle">
              {name && <span>{name}</span>}
              {hasPrice && (
                <span className="mono">
                  {name ? ' · ' : ''}
                  {formatPrice(lastClose)}
                  {hasChange && (
                    <>
                      {' '}
                      <span className={isUp ? 'text-bull' : 'text-bear'}>
                        ({formatPct(changePct)})
                      </span>
                    </>
                  )}
                </span>
              )}
            </div>
          )}
          {subindustryTags.length > 0 && (
            <div
              className="fund-tags-row is-sheet-header"
              aria-label="Sector and industry classification"
            >
              {subindustryTags.map((tag) => (
                <span key={tag} className="fund-tag-chip">
                  {tag}
                </span>
              ))}
            </div>
          )}
        </div>

        <button
          ref={closeBtnRef}
          type="button"
          className="btn-subtle fund-sheet-close"
          aria-label={`Close ${symbol || 'company'} overview`}
          autoFocus
          onClick={() => dialogRef.current?.close()}
        >
          <X size={16} aria-hidden="true" />
        </button>
      </div>

      <div className="fund-sheet-body">{renderBodyContent()}</div>

      {onOpenChart && (
        <div className="fund-sheet-footer">
          <button
            type="button"
            className="btn-subtle"
            onClick={() => {
              dialogRef.current?.close();
              onOpenChart();
            }}
          >
            <span>Open full chart</span>
            <ArrowUpRight size={14} aria-hidden="true" />
          </button>
        </div>
      )}
    </dialog>
  );
}
