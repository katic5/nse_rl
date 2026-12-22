import type { FundamentalRecord } from '../types/api';
import {
  formatInrCr,
  formatInrCurrency,
  formatMetricPct,
  formatRatio,
} from './format';

export interface MetricCell {
  key: string;
  label: string;
  formatted: string;
}

export function safeWebsiteUrl(raw: string | null | undefined): string | null {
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

export function buildSubindustryTags(
  fallbackSector: string,
  record: FundamentalRecord | null | undefined,
): string[] {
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

  return parts;
}

export function buildSubindustryText(
  fallbackSector: string,
  record: FundamentalRecord | null | undefined,
): string {
  return buildSubindustryTags(fallbackSector, record).join(' · ');
}

export function buildEquityMetrics(record: FundamentalRecord): MetricCell[] {
  return [
    // Row 1: Size & Valuation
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
      key: 'dividend_yield_pct',
      label: 'Div yield',
      formatted: formatMetricPct(record.dividend_yield_pct, 2),
    },
    // Row 2: Returns & Margins
    {
      key: 'roce_pct',
      label: 'ROCE',
      formatted: formatMetricPct(record.roce_pct, 1),
    },
    {
      key: 'roe_pct',
      label: 'ROE',
      formatted: formatMetricPct(record.roe_pct, 1),
    },
    {
      key: 'operating_margin_pct',
      label: 'OPM',
      formatted: formatMetricPct(record.operating_margin_pct, 1),
    },
    {
      key: 'profit_margin_pct',
      label: 'Net margin',
      formatted: formatMetricPct(record.profit_margin_pct, 1),
    },
    // Row 3: Per-Share, Leverage & Growth
    {
      key: 'book_value',
      label: 'Book value',
      formatted: formatInrCurrency(record.book_value),
    },
    {
      key: 'eps_ttm',
      label: 'EPS (TTM)',
      formatted: formatInrCurrency(record.eps_ttm),
    },
    {
      key: 'debt_to_equity',
      label: 'Debt / Equity',
      formatted: formatRatio(record.debt_to_equity, 2, ''),
    },
    {
      key: 'sales_cagr_3y_pct',
      label: '3Y Sales CAGR',
      formatted: formatMetricPct(record.sales_cagr_3y_pct, 1),
    },
  ];
}

export function buildIndexMetrics(record: FundamentalRecord): MetricCell[] {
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

export function hasAnyEquityMetric(record: FundamentalRecord): boolean {
  return (
    record.market_cap_cr !== null ||
    record.pe_ratio !== null ||
    record.pb_ratio !== null ||
    record.dividend_yield_pct !== null ||
    (record.roce_pct !== null && record.roce_pct !== undefined) ||
    record.roe_pct !== null ||
    (record.operating_margin_pct !== null && record.operating_margin_pct !== undefined) ||
    record.profit_margin_pct !== null ||
    (record.book_value !== null && record.book_value !== undefined) ||
    record.eps_ttm !== null ||
    record.debt_to_equity !== null ||
    (record.sales_cagr_3y_pct !== null && record.sales_cagr_3y_pct !== undefined)
  );
}

export function hasAnyIndexMetric(record: FundamentalRecord): boolean {
  return (
    record.pe_ratio !== null ||
    record.pb_ratio !== null ||
    record.dividend_yield_pct !== null
  );
}
