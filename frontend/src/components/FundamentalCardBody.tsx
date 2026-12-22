import { Fragment, useState, type ReactNode, type SyntheticEvent } from 'react';
import { ArrowUpRight } from 'lucide-react';
import type { FundamentalRecord } from '../types/api';
import {
  format52wProximity,
  formatAsOfDate,
  formatInrCr,
  formatInrCurrency,
  formatMetricPct,
  formatRatio,
} from '../lib/format';

export interface FundamentalCardBodyProps {
  symbol: string;
  name: string;
  sector: string;
  record: FundamentalRecord | null | undefined;
  loading?: boolean;
  near52wHighPct?: number | null;
  compact?: boolean;
  onOpenDetail?: () => void;
  onInteract?: () => void;
}

interface MetricCell {
  key: string;
  label: string;
  formatted: string;
}

const SUMMARY_CLAMP_THRESHOLD = 175;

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

function stopGesture(e: SyntheticEvent): void {
  e.stopPropagation();
}

export function FundamentalCardBody({
  symbol,
  name,
  sector,
  record,
  loading = false,
  near52wHighPct,
  compact = false,
  onOpenDetail,
  onInteract,
}: FundamentalCardBodyProps) {
  const [expandedSymbol, setExpandedSymbol] = useState<string | null>(null);
  const isInlineExpanded = !onOpenDetail && expandedSymbol === symbol;

  const rootClassName = `fund-body${compact ? ' is-compact' : ''}`;

  if (loading && !record) {
    return (
      <div className={rootClassName}>
        <div
          className="fund-skeleton"
          role="progressbar"
          aria-label="Loading fundamentals"
        >
          <div className="fund-skeleton-lines" aria-hidden="true">
            <div className="skeleton-bar" style={{ inlineSize: '92%' }} />
            <div className="skeleton-bar" style={{ inlineSize: '78%' }} />
            <div className="skeleton-bar" style={{ inlineSize: '46%' }} />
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
      </div>
    );
  }

  const subindustryText = buildSubindustryText(sector, record);
  const proximityRaw =
    near52wHighPct !== null && near52wHighPct !== undefined
      ? format52wProximity(near52wHighPct)
      : '--';
  const proximityText = proximityRaw !== '--' ? proximityRaw : null;

  const rawAsOf = record
    ? formatAsOfDate(record.price_adjusted_date ?? record.updated_at)
    : null;
  const asOfText =
    rawAsOf && rawAsOf !== '--' && rawAsOf !== '—' ? rawAsOf : null;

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

  const renderMetaRow = (items: Array<{ key: string; node: ReactNode }>) => {
    if (items.length === 0) return null;
    return (
      <div className="fund-meta-row">
        {items.map((entry, idx) => (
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
    );
  };

  // ETF empty state
  if (record?.instrument_type === 'etf') {
    const etfMeta: Array<{ key: string; node: ReactNode }> = [];
    if (proximityText) {
      etfMeta.push({
        key: '52w',
        node: <span className="num">{proximityText}</span>,
      });
    }
    return (
      <div className={rootClassName}>
        {subindustryText && (
          <div className="fund-subindustry">{subindustryText}</div>
        )}
        <div className="fund-empty">
          <p className="fund-empty-title">
            {name || symbol} · {record.sector || sector || 'ETF'}
          </p>
          <p>Exchange-traded fund. Corporate financial ratios do not apply.</p>
        </div>
        {renderMetaRow(etfMeta)}
      </div>
    );
  }

  // Index state (1x3 valuation grid for nse_index_archive, otherwise empty state)
  if (record?.instrument_type === 'index') {
    const indexMeta: Array<{ key: string; node: ReactNode }> = [];
    if (proximityText) {
      indexMeta.push({
        key: '52w',
        node: <span className="num">{proximityText}</span>,
      });
    }
    if (record.source === 'nse_index_archive' && hasAnyIndexMetric(record)) {
      if (asOfText) {
        indexMeta.push({
          key: 'as-of',
          node: <span className="num">As of {asOfText}</span>,
        });
      }
      return (
        <div className={rootClassName}>
          {subindustryText && (
            <div className="fund-subindustry">{subindustryText}</div>
          )}
          {renderMetricGrid(buildIndexMetrics(record), true)}
          {renderMetaRow(indexMeta)}
        </div>
      );
    }

    return (
      <div className={rootClassName}>
        {subindustryText && (
          <div className="fund-subindustry">{subindustryText}</div>
        )}
        <div className="fund-empty">
          <p className="fund-empty-title">{name || symbol}</p>
          <p>Benchmark index. Company fundamentals apply to individual NSE equities.</p>
        </div>
        {renderMetaRow(indexMeta)}
      </div>
    );
  }

  const summary = record?.summary?.trim() || null;

  // Missing equity or REIT snapshot state
  if (
    !record ||
    (record.source === 'metadata_only' && !summary && !hasAnyEquityMetric(record))
  ) {
    const fallbackMeta: Array<{ key: string; node: ReactNode }> = [];
    if (proximityText) {
      fallbackMeta.push({
        key: '52w',
        node: <span className="num">{proximityText}</span>,
      });
    }
    return (
      <div className={rootClassName}>
        {subindustryText && (
          <div className="fund-subindustry">{subindustryText}</div>
        )}
        <div className="fund-empty">
          <p>Fundamental snapshot unavailable for this stock.</p>
        </div>
        {renderMetaRow(fallbackMeta)}
      </div>
    );
  }

  const websiteUrl = safeWebsiteUrl(record.website);
  const headquarters = record.headquarters?.trim() || null;
  const canExpand = summary !== null && summary.length > SUMMARY_CLAMP_THRESHOLD;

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
          onPointerDown={stopGesture}
          onTouchStart={stopGesture}
          onDoubleClick={stopGesture}
          onClick={(e) => {
            e.stopPropagation();
            onInteract?.();
          }}
        >
          <span>Website</span>
          <ArrowUpRight size={13} aria-hidden="true" />
        </a>
      ),
    });
  }
  if (proximityText) {
    metaItems.push({
      key: '52w',
      node: <span className="num">{proximityText}</span>,
    });
  }
  if (asOfText) {
    metaItems.push({
      key: 'as-of',
      node: <span className="num">As of {asOfText}</span>,
    });
  }

  return (
    <div className={rootClassName}>
      {subindustryText && (
        <div className="fund-subindustry">{subindustryText}</div>
      )}

      {summary && (
        <div className="fund-overview-wrap">
          <p
            className={
              isInlineExpanded ? 'fund-overview' : 'fund-overview is-clamped'
            }
          >
            {summary}
          </p>
          {canExpand &&
            (onOpenDetail ? (
              <button
                type="button"
                className="fund-read-more"
                aria-haspopup="dialog"
                aria-label={`Read more about ${symbol}`}
                onPointerDown={stopGesture}
                onTouchStart={stopGesture}
                onDoubleClick={stopGesture}
                onClick={(e) => {
                  e.stopPropagation();
                  onInteract?.();
                  onOpenDetail();
                }}
              >
                Read more
              </button>
            ) : (
              <button
                type="button"
                className="fund-read-more"
                aria-expanded={isInlineExpanded}
                aria-label={
                  isInlineExpanded
                    ? `Show less about ${symbol}`
                    : `Read more about ${symbol}`
                }
                onClick={() =>
                  setExpandedSymbol((prev) => (prev === symbol ? null : symbol))
                }
              >
                {isInlineExpanded ? 'Show less' : 'Read more'}
              </button>
            ))}
        </div>
      )}

      {renderMetricGrid(buildEquityMetrics(record))}

      {renderMetaRow(metaItems)}
    </div>
  );
}
