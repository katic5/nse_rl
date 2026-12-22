import { memo, useId, type SyntheticEvent } from 'react';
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
        const headingId = `${baseId}-${section.key}`;
        const table = section.table;
        const years = table?.years ?? [];
        const visibleRows = table
          ? table.rows.filter((row) => hasAnyFiniteValue(row, years.length))
          : [];
        const basisLabel = formatBasisLabel(table?.basis ?? statements?.basis);
        const unitLabel = (table?.unit || statements?.unit || '₹ Cr').trim();

        return (
          <section
            key={section.key}
            className="fin-stmt-block"
            aria-labelledby={headingId}
          >
            <div className="fin-stmt-header">
              <h3 id={headingId} className="fin-stmt-title">
                {section.title}
              </h3>
              <span className="fin-stmt-badge">
                {basisLabel} · {unitLabel}
              </span>
            </div>

            {years.length === 0 || visibleRows.length === 0 ? (
              <p className="fin-stmt-empty">Consolidated figures unavailable.</p>
            ) : (
              <div
                className="fin-table-scroll"
                role="region"
                aria-labelledby={headingId}
                tabIndex={0}
                onDoubleClick={stopDoubleClick}
              >
                <table className="fin-table">
                  <caption className="visually-hidden">
                    {symbol} {section.title} ({basisLabel}, {unitLabel})
                  </caption>
                  <thead>
                    <tr>
                      <th scope="col" className="fin-col-label">
                        Particulars
                      </th>
                      {years.map((year, colIdx) => (
                        <th
                          key={`${section.key}-y-${colIdx}-${year}`}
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
                    {visibleRows.map((row) => {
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
                            const isNegative =
                              !isMissing && formatted.startsWith('\u2212');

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
      })}
    </div>
  );
});
