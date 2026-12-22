import {
  memo,
  useCallback,
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type SyntheticEvent,
} from 'react';
import type {
  FinancialStatementRow,
  FinancialStatementsRecord,
  FinancialStatementTable,
} from '../types/api';
import { formatStatementValue } from '../lib/format';

export interface FinancialStatementsSectionProps {
  symbol: string;
  statements: FinancialStatementsRecord | null | undefined;
  loading?: boolean;
  variant?: 'card' | 'dialog';
}

interface StatementSectionSpec {
  key: 'profit_loss' | 'balance_sheet' | 'cash_flow';
  title: string;
  table: FinancialStatementTable | null | undefined;
}

interface StatementTableBlockProps {
  symbol: string;
  sectionKey: StatementSectionSpec['key'];
  title: string;
  headingId: string;
  basisLabel: string;
  unitLabel: string;
  years: string[];
  rows: FinancialStatementRow[];
}

function stopDoubleClick(e: SyntheticEvent): void {
  e.stopPropagation();
}

function formatBasisLabel(basis: 'consolidated' | 'standalone' | undefined): string {
  return basis === 'standalone' ? 'Standalone' : 'Consolidated';
}

function hasAnyFiniteValue(row: FinancialStatementRow, colCount: number): boolean {
  const limit = Math.min(row.values.length, colCount);
  for (let i = 0; i < limit; i += 1) {
    const val = row.values[i];
    if (val !== null && val !== undefined && Number.isFinite(val)) {
      return true;
    }
  }
  return false;
}

function renderSkeletonTables(variant: 'card' | 'dialog') {
  const sections = ['Profit & Loss', 'Balance Sheet', 'Cash Flows'] as const;
  return (
    <div
      className={`fin-statements is-${variant}`}
      role="progressbar"
      aria-label="Loading financial statements"
    >
      {sections.map((title) => (
        <section key={title} className="fin-stmt-block">
          <div className="fin-stmt-header">
            <h3 className="fin-stmt-title">{title}</h3>
            <span className="skeleton-bar" style={{ inlineSize: '96px', blockSize: '10px' }} />
          </div>
          <div className="fin-stmt-skeleton" aria-hidden="true">
            <div className="skeleton-bar" style={{ inlineSize: '100%' }} />
            <div className="skeleton-bar" style={{ inlineSize: '94%' }} />
            <div className="skeleton-bar" style={{ inlineSize: '88%' }} />
          </div>
        </section>
      ))}
    </div>
  );
}

const StatementTableBlock = memo(function StatementTableBlock({
  symbol,
  sectionKey,
  title,
  headingId,
  basisLabel,
  unitLabel,
  years,
  rows,
}: StatementTableBlockProps) {
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const userScrolledRef = useRef(false);
  const programmaticScrollLeftRef = useRef<number | null>(null);
  const [canScrollLeft, setCanScrollLeft] = useState(false);

  const yearsKey = years.join('|');
  const resetKey = `${symbol}::${yearsKey}`;
  const hasData = years.length > 0 && rows.length > 0;

  const syncScrollState = useCallback((el: HTMLDivElement) => {
    const maxScroll = Math.max(0, el.scrollWidth - el.clientWidth);
    const nextCanScrollLeft = maxScroll > 2 && el.scrollLeft > 2;
    setCanScrollLeft((prev) => (prev === nextCanScrollLeft ? prev : nextCanScrollLeft));
  }, []);

  // Default to the rightmost (latest) columns while preserving chronological LTR order;
  // re-snap on symbol/years change or layout resize (e.g. <dialog> open) unless user scrolled manually.
  useLayoutEffect(() => {
    userScrolledRef.current = false;
    programmaticScrollLeftRef.current = null;

    if (!hasData) {
      setCanScrollLeft(false);
      return;
    }

    const el = scrollRef.current;
    if (!el) return;

    const snapToLatest = () => {
      if (el.clientWidth === 0) return;
      const maxScroll = Math.max(0, el.scrollWidth - el.clientWidth);
      if (maxScroll > 1 && Math.abs(el.scrollLeft - maxScroll) > 1) {
        programmaticScrollLeftRef.current = maxScroll;
        el.scrollLeft = maxScroll;
      } else if (maxScroll <= 1 && el.scrollLeft !== 0) {
        programmaticScrollLeftRef.current = 0;
        el.scrollLeft = 0;
      }
      syncScrollState(el);
    };

    snapToLatest();

    const rafId = requestAnimationFrame(() => {
      if (!userScrolledRef.current) {
        snapToLatest();
      }
    });

    let ro: ResizeObserver | null = null;
    if (typeof ResizeObserver === 'function') {
      ro = new ResizeObserver(() => {
        if (!userScrolledRef.current) {
          snapToLatest();
        } else {
          syncScrollState(el);
        }
      });
      ro.observe(el);
      if (el.firstElementChild) {
        ro.observe(el.firstElementChild);
      }
    }

    return () => {
      cancelAnimationFrame(rafId);
      ro?.disconnect();
    };
  }, [resetKey, hasData, syncScrollState]);

  const handleScroll = useCallback(() => {
    const el = scrollRef.current;
    if (!el) return;
    const expected = programmaticScrollLeftRef.current;
    if (expected !== null && Math.abs(el.scrollLeft - expected) <= 2) {
      programmaticScrollLeftRef.current = null;
      syncScrollState(el);
      return;
    }
    programmaticScrollLeftRef.current = null;
    userScrolledRef.current = true;
    syncScrollState(el);
  }, [syncScrollState]);

  const handleScrollEarlier = useCallback(() => {
    const el = scrollRef.current;
    if (!el) return;
    userScrolledRef.current = true;
    programmaticScrollLeftRef.current = null;
    const prefersReducedMotion =
      typeof window !== 'undefined' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const step = Math.max(140, Math.round(el.clientWidth * 0.55));
    el.scrollTo({
      left: Math.max(0, el.scrollLeft - step),
      behavior: prefersReducedMotion ? 'auto' : 'smooth',
    });
  }, []);

  return (
    <section className="fin-stmt-block" aria-labelledby={headingId}>
      <div className="fin-stmt-header">
        <h3 id={headingId} className="fin-stmt-title">
          {title}
        </h3>
        <div className="fin-stmt-header-meta">
          {canScrollLeft && (
            <button
              type="button"
              className="fin-scroll-cue"
              aria-label={`Scroll ${title} left to earlier years`}
              onClick={handleScrollEarlier}
            >
              ← Earlier
            </button>
          )}
          <span className="fin-stmt-badge">
            {basisLabel} · {unitLabel}
          </span>
        </div>
      </div>

      {!hasData ? (
        <p className="fin-stmt-empty">Consolidated figures unavailable.</p>
      ) : (
        <div
          ref={scrollRef}
          className={`fin-table-scroll${canScrollLeft ? ' can-scroll-left' : ''}`}
          role="region"
          aria-labelledby={headingId}
          tabIndex={0}
          onScroll={handleScroll}
          onDoubleClick={stopDoubleClick}
        >
          <table className="fin-table">
            <caption className="visually-hidden">
              {symbol} {title} ({basisLabel}, {unitLabel})
            </caption>
            <thead>
              <tr>
                <th scope="col" className="fin-col-label">
                  Particulars
                </th>
                {years.map((year, colIdx) => (
                  <th
                    key={`${sectionKey}-y-${colIdx}-${year}`}
                    scope="col"
                    className={`fin-col-num num${
                      colIdx === years.length - 1 ? ' is-latest' : ''
                    }`}
                  >
                    {year}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => {
                const emphasisClass =
                  row.emphasis === 'total'
                    ? 'is-total'
                    : row.emphasis === 'subtotal'
                      ? 'is-subtotal'
                      : undefined;
                const fmt = row.format ?? 'cr';

                return (
                  <tr key={row.key} className={emphasisClass}>
                    <th scope="row" className="fin-row-label">
                      {row.label}
                    </th>
                    {years.map((year, colIdx) => {
                      const rawVal = row.values[colIdx] ?? null;
                      const formatted = formatStatementValue(rawVal, fmt);
                      const isMissing = formatted === '—';
                      const isNegative = !isMissing && formatted.startsWith('\u2212');

                      return (
                        <td
                          key={`${row.key}-${colIdx}-${year}`}
                          className={`fin-val num${
                            isNegative ? ' is-negative' : ''
                          }${isMissing ? ' is-missing' : ''}`}
                          aria-label={isMissing ? 'Not available' : undefined}
                        >
                          {formatted}
                        </td>
                      );
                    })}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
});

export const FinancialStatementsSection = memo(function FinancialStatementsSection({
  symbol,
  statements,
  loading = false,
  variant = 'card',
}: FinancialStatementsSectionProps) {
  const baseId = useId();

  if (loading && !statements) {
    return renderSkeletonTables(variant);
  }

  const sections: StatementSectionSpec[] = [
    { key: 'profit_loss', title: 'Profit & Loss', table: statements?.profit_loss },
    { key: 'balance_sheet', title: 'Balance Sheet', table: statements?.balance_sheet },
    { key: 'cash_flow', title: 'Cash Flows', table: statements?.cash_flow },
  ];

  const hasAnyTable = sections.some(
    (s) =>
      s.table &&
      s.table.years.length > 0 &&
      s.table.rows.some((r) => hasAnyFiniteValue(r, s.table!.years.length)),
  );

  if (!hasAnyTable) {
    return (
      <div className={`fin-statements is-${variant}`}>
        <p className="fin-stmt-empty">
          5-year consolidated financial statements unavailable for this stock.
        </p>
      </div>
    );
  }

  return (
    <div className={`fin-statements is-${variant}`}>
      {sections.map((section) => {
        const table = section.table;
        const years = table?.years ?? [];
        const visibleRows = table
          ? table.rows.filter((row) => hasAnyFiniteValue(row, years.length))
          : [];
        const basisLabel = formatBasisLabel(table?.basis ?? statements?.basis);
        const unitLabel = (table?.unit || statements?.unit || '₹ Cr').trim();

        return (
          <StatementTableBlock
            key={section.key}
            symbol={symbol}
            sectionKey={section.key}
            title={section.title}
            headingId={`${baseId}-${section.key}`}
            basisLabel={basisLabel}
            unitLabel={unitLabel}
            years={years}
            rows={visibleRows}
          />
        );
      })}
    </div>
  );
});
