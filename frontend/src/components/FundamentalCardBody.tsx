import { Fragment, memo, useState, type ReactNode, type SyntheticEvent } from 'react';
import type { FinancialStatementsRecord, FundamentalRecord } from '../types/api';
import { formatAsOfDate } from '../lib/format';
import {
  buildEquityMetrics,
  buildIndexMetrics,
  buildSubindustryTags,
  hasAnyEquityMetric,
  hasAnyIndexMetric,
  type MetricCell,
} from '../lib/fundamentalMetrics';
import { FinancialStatementsSection } from './FinancialStatementsSection';

export interface FundamentalCardBodyProps {
  symbol: string;
  name: string;
  sector: string;
  record: FundamentalRecord | null | undefined;
  statements?: FinancialStatementsRecord | null | undefined;
  loading?: boolean;
  statementsLoading?: boolean;
  compact?: boolean;
  onOpenDetail?: () => void;
  onInteract?: () => void;
}

const SUMMARY_CLAMP_THRESHOLD = 175;
const SKELETON_CELL_INDICES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] as const;

function stopGesture(e: SyntheticEvent): void {
  e.stopPropagation();
}

export const FundamentalCardBody = memo(function FundamentalCardBody({
  symbol,
  name,
  sector,
  record,
  statements,
  loading = false,
  statementsLoading = false,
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
            <div className="skeleton-bar" style={{ inlineSize: '74%' }} />
          </div>
          <div className="fund-skeleton-grid" aria-hidden="true">
            {SKELETON_CELL_INDICES.map((idx) => (
              <div key={idx} className="fund-metric-cell">
                <div className="skeleton-bar" style={{ inlineSize: '58%' }} />
                <div className="skeleton-bar" style={{ inlineSize: '74%' }} />
              </div>
            ))}
          </div>
          <div className="fin-statements is-card" aria-hidden="true">
            {['Profit & Loss', 'Balance Sheet', 'Cash Flows'].map((label) => (
              <div key={label} className="fin-stmt-block">
                <div className="fin-stmt-header">
                  <span className="skeleton-bar" style={{ inlineSize: '112px' }} />
                  <span className="skeleton-bar" style={{ inlineSize: '84px', blockSize: '10px' }} />
                </div>
                <div className="fin-stmt-skeleton">
                  <div className="skeleton-bar" style={{ inlineSize: '100%' }} />
                  <div className="skeleton-bar" style={{ inlineSize: '94%' }} />
                  <div className="skeleton-bar" style={{ inlineSize: '86%' }} />
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    );
  }

  const subindustryTags = buildSubindustryTags(sector, record);
  const resolvedStatements = statements ?? record?.statements ?? null;

  const rawAsOf = record
    ? formatAsOfDate(record.price_adjusted_date ?? record.updated_at)
    : null;
  const asOfText =
    rawAsOf && rawAsOf !== '--' && rawAsOf !== '—' ? rawAsOf : null;

  const renderTagsRow = () => {
    if (subindustryTags.length === 0) return null;
    return (
      <div className="fund-tags-row" aria-label="Sector and industry classification">
        {subindustryTags.map((tag) => (
          <span key={tag} className="fund-tag-chip">
            {tag}
          </span>
        ))}
      </div>
    );
  };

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

  const dateOnlyMeta: Array<{ key: string; node: ReactNode }> = asOfText
    ? [{ key: 'as-of', node: <span className="num">As of {asOfText}</span> }]
    : [];

  // ETF empty state (Fundamental Tab footer keeps ONLY date)
  if (record?.instrument_type === 'etf') {
    return (
      <div className={rootClassName}>
        {renderTagsRow()}
        <div className="fund-empty">
          <p className="fund-empty-title">
            {name || symbol} · {record.sector || sector || 'ETF'}
          </p>
          <p>Exchange-traded fund. Corporate financial ratios do not apply.</p>
        </div>
        {renderMetaRow(dateOnlyMeta)}
      </div>
    );
  }

  // Index state (1x3 valuation grid for nse_index_archive, otherwise empty state)
  if (record?.instrument_type === 'index') {
    if (record.source === 'nse_index_archive' && hasAnyIndexMetric(record)) {
      return (
        <div className={rootClassName}>
          {renderTagsRow()}
          <section className="fund-section-compartment is-snapshot">
            <div className="fund-section-head">
              <h3 className="fund-section-heading">Index Valuation</h3>
            </div>
            {renderMetricGrid(buildIndexMetrics(record), true)}
          </section>
          {renderMetaRow(dateOnlyMeta)}
        </div>
      );
    }

    return (
      <div className={rootClassName}>
        {renderTagsRow()}
        <div className="fund-empty">
          <p className="fund-empty-title">{name || symbol}</p>
          <p>Benchmark index. Company fundamentals apply to individual NSE equities.</p>
        </div>
        {renderMetaRow(dateOnlyMeta)}
      </div>
    );
  }

  const summary = record?.summary?.trim() || null;

  // Missing equity or REIT snapshot state (still render statements if present)
  if (
    !record ||
    (record.source === 'metadata_only' &&
      !summary &&
      !hasAnyEquityMetric(record) &&
      !resolvedStatements)
  ) {
    return (
      <div className={rootClassName}>
        {renderTagsRow()}
        <div className="fund-empty">
          <p>Fundamental snapshot unavailable for this stock.</p>
        </div>
        {onOpenDetail && (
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
        )}
        {renderMetaRow(dateOnlyMeta)}
      </div>
    );
  }

  const canInlineExpand = summary !== null && summary.length > SUMMARY_CLAMP_THRESHOLD;
  const statementsBasisSubtitle = resolvedStatements
    ? `${resolvedStatements.basis === 'standalone' ? 'Standalone' : 'Consolidated'} · ${
        resolvedStatements.unit || '₹ Cr'
      }`
    : null;

  return (
    <div className={rootClassName}>
      {renderTagsRow()}

      {(summary || onOpenDetail) && (
        <section className="fund-about-box" aria-label="About Company">
          <h3 className="fund-compartment-eyebrow">About Company</h3>
          {summary && (
            <p
              className={
                isInlineExpanded ? 'fund-about-text' : 'fund-about-text is-clamped'
              }
            >
              {summary}
            </p>
          )}
          {onOpenDetail ? (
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
            canInlineExpand && (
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
            )
          )}
        </section>
      )}

      <section className="fund-section-compartment is-snapshot">
        <div className="fund-section-head">
          <h3 className="fund-section-heading">Financial Snapshot</h3>
        </div>
        {renderMetricGrid(buildEquityMetrics(record))}
      </section>

      <section className="fund-section-compartment is-statements">
        <div className="fund-section-head">
          <h3 className="fund-section-heading">Financial Statements</h3>
          {statementsBasisSubtitle && (
            <span className="fund-section-sub">{statementsBasisSubtitle}</span>
          )}
        </div>
        <FinancialStatementsSection
          symbol={symbol}
          statements={resolvedStatements}
          loading={statementsLoading}
          variant="card"
          headingLevel="h4"
        />
      </section>

      {renderMetaRow(dateOnlyMeta)}
    </div>
  );
});
