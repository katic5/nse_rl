import { Fragment, useEffect, useId, useRef, type ReactNode } from 'react';
import { ArrowUpRight, X } from 'lucide-react';
import type { FundamentalRecord } from '../types/api';
import {
  format52wProximity,
  formatAsOfDate,
  formatInrCr,
  formatInrCurrency,
  formatMetricPct,
  formatPct,
  formatPrice,
  formatRatio,
} from '../lib/format';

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

interface MetricCell {
  key: string;
  label: string;
  formatted: string;
}

function safeWebsiteUrl(raw: string | null | undefined): string | null {
  if (!raw) return null;
  const trimmed = raw.trim();
  if (!trimmed) return null;
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol === 'http:' || parsed.protocol === 'https:') {
      return parsed.href;
    }
    return null;
  } catch {
    return null;
  }
}

function buildSubindustryText(
  fallbackSector: string,
  record: FundamentalRecord | null | undefined,
): string {
  const displaySector = (record?.sector || fallbackSector || '').trim();
  const displayIndustry = (record?.industry ?? '').trim();
  const parts: string[] = [];

  if (displaySector) {
    parts.push(displaySector);
  }
  if (
    displayIndustry &&
    displayIndustry.toLowerCase() !== displaySector.toLowerCase()
  ) {
    parts.push(displayIndustry);
  }
  if (record?.instrument_type === 'reit') {
    parts.push('REIT');
  }

  return parts.join(' · ');
}

function buildEquityMetrics(record: FundamentalRecord): MetricCell[] {
  return [
    {
      key: 'market_cap_cr',
      label: 'Market cap',
      formatted: formatInrCr(record.market_cap_cr),
    },
    {
      key: 'pe_ratio',
      label: 'P/E',
      formatted: formatRatio(record.pe_ratio, 1, 'x'),
    },
    {
      key: 'pb_ratio',
      label: 'P/B',
      formatted: formatRatio(record.pb_ratio, 2, 'x'),
    },
    {
      key: 'roe_pct',
      label: 'ROE',
      formatted: formatMetricPct(record.roe_pct, 1),
    },
    {
      key: 'debt_to_equity',
      label: 'Debt / Equity',
      formatted: formatRatio(record.debt_to_equity, 2, ''),
    },
    {
      key: 'dividend_yield_pct',
      label: 'Div yield',
      formatted: formatMetricPct(record.dividend_yield_pct, 2),
    },
    {
      key: 'eps_ttm',
      label: 'EPS (TTM)',
      formatted: formatInrCurrency(record.eps_ttm),
    },
    {
      key: 'profit_margin_pct',
      label: 'Net margin',
      formatted: formatMetricPct(record.profit_margin_pct, 1),
    },
  ];
}

function buildIndexMetrics(record: FundamentalRecord): MetricCell[] {
  return [
    {
      key: 'pe_ratio',
      label: 'P/E',
      formatted: formatRatio(record.pe_ratio, 1, 'x'),
    },
    {
      key: 'pb_ratio',
      label: 'P/B',
      formatted: formatRatio(record.pb_ratio, 2, 'x'),
    },
    {
      key: 'dividend_yield_pct',
      label: 'Div yield',
      formatted: formatMetricPct(record.dividend_yield_pct, 2),
    },
  ];
}

function hasAnyEquityMetric(record: FundamentalRecord): boolean {
  return (
    record.market_cap_cr !== null ||
    record.pe_ratio !== null ||
    record.pb_ratio !== null ||
    record.roe_pct !== null ||
    record.debt_to_equity !== null ||
    record.dividend_yield_pct !== null ||
    record.eps_ttm !== null ||
    record.profit_margin_pct !== null
  );
}

function hasAnyIndexMetric(record: FundamentalRecord): boolean {
  return (
    record.pe_ratio !== null ||
    record.pb_ratio !== null ||
    record.dividend_yield_pct !== null
  );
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

  const subindustryText = buildSubindustryText(sector, record);
  const summary = record?.summary?.trim() || null;
  const websiteUrl = safeWebsiteUrl(record?.website);
  const headquarters = record?.headquarters?.trim() || null;

  const hasPrice =
    lastClose !== null && lastClose !== undefined && Number.isFinite(lastClose);
  const hasChange =
    changePct !== null && changePct !== undefined && Number.isFinite(changePct);
  const isUp = (changePct ?? 0) >= 0;

  const has52wLow =
    low52w !== null && low52w !== undefined && Number.isFinite(low52w);
  const has52wHigh =
    high52w !== null && high52w !== undefined && Number.isFinite(high52w);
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
            {[0, 1, 2, 3, 4, 5, 6, 7].map((idx) => (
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
        <div className="fund-empty">
          <p className="fund-empty-title">
            {name || symbol} · {record.sector || sector || 'ETF'}
          </p>
          <p>Exchange-traded fund. Corporate financial ratios do not apply.</p>
        </div>
      );
    }

    if (record?.instrument_type === 'index') {
      if (record.source === 'nse_index_archive' && hasAnyIndexMetric(record)) {
        return (
          <div className="fund-sheet-section">
            <h2 className="fund-sheet-section-title">Index valuation</h2>
            {renderMetricGrid(buildIndexMetrics(record), true)}
          </div>
        );
      }
      return (
        <div className="fund-empty">
          <p className="fund-empty-title">{name || symbol}</p>
          <p>Benchmark index. Company fundamentals apply to individual NSE equities.</p>
        </div>
      );
    }

    if (
      !record ||
      (record.source === 'metadata_only' &&
        !summary &&
        !hasAnyEquityMetric(record))
    ) {
      return (
        <div className="fund-empty">
          <p>Fundamental snapshot unavailable for this stock.</p>
        </div>
      );
    }

    return (
      <>
        {summary && (
          <div className="fund-sheet-section">
            <h2 className="fund-sheet-section-title">Company overview</h2>
            <p className="fund-overview">{summary}</p>
          </div>
        )}

        <div className="fund-sheet-section">
          <h2 className="fund-sheet-section-title">Key fundamentals</h2>
          {renderMetricGrid(buildEquityMetrics(record))}
        </div>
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
          <h1 id={titleId} className="fund-sheet-title">
            {symbol || 'Fundamentals'}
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
          {subindustryText && (
            <div className="fund-subindustry">{subindustryText}</div>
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

      <div className="fund-sheet-body">
        {renderBodyContent()}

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
              <div className="fund-metric-cell">
                <dt className="fund-metric-label">52W position</dt>
                <dd className="fund-metric-val num">{proximityText}</dd>
              </div>
            )}
          </dl>
        )}

        {metaItems.length > 0 && (
          <div className="fund-meta-row">
            {metaItems.map((entry, idx) => (
              <Fragment key={entry.key}>
                {idx > 0 && (
                  <span aria-hidden="true">·</span>
                )}
                {entry.node}
              </Fragment>
            ))}
          </div>
        )}
      </div>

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
