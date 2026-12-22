import { Fragment, useEffect, useId, useRef, type ReactNode } from 'react';
import { ArrowUpRight, X } from 'lucide-react';
import type { FinancialStatementsRecord, FundamentalRecord } from '../types/api';
import {
  format52wProximity,
  formatAsOfDate,
  formatInrCurrency,
  formatPct,
  formatPrice,
} from '../lib/format';
import {
  buildEquityMetrics,
  buildIndexMetrics,
  buildSubindustryTags,
  hasAnyEquityMetric,
  hasAnyIndexMetric,
  safeWebsiteUrl,
  type MetricCell,
} from '../lib/fundamentalMetrics';
import { FinancialStatementsSection } from './FinancialStatementsSection';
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
  statements?: FinancialStatementsRecord | null | undefined;
  loading?: boolean;
  statementsLoading?: boolean;
  onOpenChart?: () => void;
}

const SKELETON_CELL_INDICES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] as const;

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
  statements,
  loading = false,
  statementsLoading = false,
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
  const headquarters = record?.headquarters?.trim() || null;
  const resolvedStatements = statements ?? record?.statements ?? null;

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
  if (websiteUrl) {
    metaItems.push({
      key: 'website',
      node: (
        <a
          href={websiteUrl}
          target="_blank"
          rel="noopener noreferrer"
          className="fund-meta-link"
          aria-label={`Website for ${name || symbol}`}
        >
          <span>Website</span>
          <ArrowUpRight size={13} aria-hidden="true" />
        </a>
      ),
    });
  }
  if (asOfText) {
    metaItems.push({
      key: 'as-of',
      node: <span className="num">As of {asOfText}</span>,
    });
  }

  const renderMetricGrid = (cells: MetricCell[], isIndexGrid = false) => (
    <div className="fund-metrics-frame">
      <dl className={`fund-metrics-grid${isIndexGrid ? ' is-index' : ''}`}>
        {cells.map((cell) => {
          const isMissing = cell.formatted === '—' || cell.formatted === '--';
          return (
            <div key={cell.key} className="fund-metric-cell">
              <dt className="fund-metric-label">{cell.label}</dt>
              <dd
                className={`fund-metric-val num${isMissing ? ' is-missing' : ''}`}
                aria-label={isMissing ? 'Not available' : undefined}
              >
                {isMissing ? '—' : cell.formatted}
              </dd>
            </div>
          );
        })}
      </dl>
    </div>
  );

  const renderCompanyMetaAndRange = () => (
    <>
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
    </>
  );

  const renderBodyContent = () => {
    if (loading && !record) {
      return (
        <div
          className="fund-skeleton"
          role="progressbar"
          aria-label="Loading fundamentals"
        >
          <div className="fund-skeleton-lines" aria-hidden="true">
            <div className="skeleton-bar" style={{ inlineSize: '94%' }} />
            <div className="skeleton-bar" style={{ inlineSize: '86%' }} />
            <div className="skeleton-bar" style={{ inlineSize: '64%' }} />
          </div>
          <div className="fund-skeleton-grid" aria-hidden="true">
            {SKELETON_CELL_INDICES.map((idx) => (
              <div key={idx} className="fund-metric-cell">
                <div className="skeleton-bar" style={{ inlineSize: '58%' }} />
                <div className="skeleton-bar" style={{ inlineSize: '74%' }} />
              </div>
            ))}
          </div>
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
            <p>Exchange-traded fund. Corporate financial ratios do not apply.</p>
          </div>
          {renderCompanyMetaAndRange()}
        </>
      );
    }

    if (record?.instrument_type === 'index') {
      if (record.source === 'nse_index_archive' && hasAnyIndexMetric(record)) {
        return (
          <>
            {renderCompanyMetaAndRange()}
            <div className="fund-sheet-section">
              <h2 className="fund-sheet-section-title">Index valuation</h2>
              {renderMetricGrid(buildIndexMetrics(record), true)}
            </div>
          </>
        );
      }
      return (
        <>
          <div className="fund-empty">
            <p className="fund-empty-title">{name || symbol}</p>
            <p>Benchmark index. Company fundamentals apply to individual NSE equities.</p>
          </div>
          {renderCompanyMetaAndRange()}
        </>
      );
    }

    if (
      !record ||
      (record.source === 'metadata_only' &&
        !summary &&
        !hasAnyEquityMetric(record) &&
        !resolvedStatements)
    ) {
      return (
        <>
          <div className="fund-empty">
            <p>Fundamental snapshot unavailable for this stock.</p>
          </div>
          {renderCompanyMetaAndRange()}
        </>
      );
    }

    return (
      <>
        {summary && (
          <section className="fund-about-box" aria-label="About Company">
            <h2 className="fund-compartment-eyebrow">About Company</h2>
            <p className="fund-about-text">{summary}</p>
          </section>
        )}

        {renderCompanyMetaAndRange()}

        <section className="fund-section-compartment is-snapshot">
          <div className="fund-section-head">
            <h2 className="fund-section-heading">Financial Snapshot</h2>
          </div>
          {renderMetricGrid(buildEquityMetrics(record))}
        </section>

        <section className="fund-section-compartment is-statements">
          <div className="fund-section-head">
            <h2 className="fund-section-heading">Financial Statements</h2>
            {resolvedStatements && (
              <span className="fund-section-sub">
                {resolvedStatements.basis === 'standalone' ? 'Standalone' : 'Consolidated'} ·{' '}
                {resolvedStatements.unit || '₹ Cr'}
              </span>
            )}
          </div>
          <FinancialStatementsSection
            symbol={symbol}
            statements={resolvedStatements}
            loading={statementsLoading}
            variant="dialog"
            headingLevel="h3"
          />
        </section>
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
            <span>{symbol || 'Fundamentals'}</span>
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
            <div className="fund-tags-row is-sheet-header" aria-label="Sector and industry classification">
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
          aria-label={`Close ${symbol || 'company'} fundamentals`}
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
