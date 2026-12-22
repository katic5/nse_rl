import type { FinancialStatementFormat } from '../types/api';

export function formatPrice(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '--';
  return new Intl.NumberFormat('en-IN', {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  }).format(value);
}

export function formatPct(value: number | null | undefined, showPlus = true): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '--';
  const sign = showPlus && value > 0 ? '+' : '';
  return `${sign}${value.toFixed(2)}%`;
}

export function formatScore(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '--';
  return `${Math.round(value)}%`;
}

export function formatVolume(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '--';
  if (value >= 1e7) return `${(value / 1e7).toFixed(2)} Cr`;
  if (value >= 1e5) return `${(value / 1e5).toFixed(2)} L`;
  if (value >= 1e3) return `${(value / 1e3).toFixed(1)} K`;
  return String(Math.round(value));
}

export function formatDateShort(dateStr: string | null | undefined): string {
  if (!dateStr) return '--';
  const parsed = new Date(dateStr);
  if (Number.isNaN(parsed.getTime())) return dateStr;
  return new Intl.DateTimeFormat('en-IN', {
    day: '2-digit',
    month: 'short',
    year: 'numeric',
  }).format(parsed);
}

export function formatTimestamp(dateStr: string | null | undefined): string {
  if (!dateStr) return '--';
  const parsed = new Date(dateStr);
  if (Number.isNaN(parsed.getTime())) return dateStr;
  return new Intl.DateTimeFormat('en-IN', {
    day: '2-digit',
    month: 'short',
    hour: '2-digit',
    minute: '2-digit',
  }).format(parsed);
}

export function format52wProximity(pct: number | null | undefined): string {
  if (pct === null || pct === undefined || Number.isNaN(pct)) return '--';
  if (Math.abs(pct) < 0.15) return 'At 52W high';
  return `${pct.toFixed(1)}% from 52W high`;
}

const MISSING_VALUE = '—';

const INR_INT_FORMATTER = new Intl.NumberFormat('en-IN', {
  maximumFractionDigits: 0,
});

const INR_CURRENCY_FORMATTER = new Intl.NumberFormat('en-IN', {
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});

const IST_DATE_FORMATTER = new Intl.DateTimeFormat('en-IN', {
  day: '2-digit',
  month: 'short',
  year: 'numeric',
  timeZone: 'Asia/Kolkata',
});

const DATE_ONLY_RE = /^(\d{4})-(\d{2})-(\d{2})$/;

export function formatInrCr(cr: number | null | undefined): string {
  if (cr === null || cr === undefined || !Number.isFinite(cr)) return MISSING_VALUE;
  const abs = Math.abs(cr);
  const sign = cr < 0 && abs >= 0.05 ? '-' : '';
  if (abs >= 100_000 || Math.round(abs) >= 100_000) {
    return `${sign}₹${(abs / 1e5).toFixed(2)}L Cr`;
  }
  if (abs >= 1_000) {
    return `${sign}₹${INR_INT_FORMATTER.format(Math.round(abs))} Cr`;
  }
  return `${sign}₹${abs.toFixed(1)} Cr`;
}

export function formatRatio(
  val: number | null | undefined,
  decimals = 1,
  suffix = 'x',
): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return MISSING_VALUE;
  const threshold = 0.5 * 10 ** -decimals;
  const safe = Object.is(val, -0) || Math.abs(val) < threshold ? 0 : val;
  return `${safe.toFixed(decimals)}${suffix}`;
}

export function formatMetricPct(val: number | null | undefined, decimals = 1): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return MISSING_VALUE;
  const threshold = 0.5 * 10 ** -decimals;
  const safe = Object.is(val, -0) || Math.abs(val) < threshold ? 0 : val;
  return `${safe.toFixed(decimals)}%`;
}

export function formatInrCurrency(val: number | null | undefined): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return MISSING_VALUE;
  const safe = Object.is(val, -0) || Math.abs(val) < 0.005 ? 0 : val;
  const sign = safe < 0 ? '-' : '';
  return `${sign}₹${INR_CURRENCY_FORMATTER.format(Math.abs(safe))}`;
}

const INR_ONE_DEC_FORMATTER = new Intl.NumberFormat('en-IN', {
  minimumFractionDigits: 1,
  maximumFractionDigits: 1,
});

const UNICODE_MINUS = '\u2212';

export function formatStatementValue(
  val: number | null | undefined,
  format: FinancialStatementFormat = 'cr',
): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return MISSING_VALUE;

  if (format === 'pct') {
    const safe = Object.is(val, -0) || Math.abs(val) < 0.05 ? 0 : val;
    const sign = safe < 0 ? UNICODE_MINUS : '';
    return `${sign}${Math.abs(safe).toFixed(1)}%`;
  }

  if (format === 'eps') {
    const safe = Object.is(val, -0) || Math.abs(val) < 0.005 ? 0 : val;
    const sign = safe < 0 ? UNICODE_MINUS : '';
    return `${sign}${INR_CURRENCY_FORMATTER.format(Math.abs(safe))}`;
  }

  if (format === 'ratio') {
    const safe = Object.is(val, -0) || Math.abs(val) < 0.005 ? 0 : val;
    const sign = safe < 0 ? UNICODE_MINUS : '';
    return `${sign}${Math.abs(safe).toFixed(2)}`;
  }

  // Default: 'cr' (₹ Crores, en-IN Indian digit grouping)
  const abs = Math.abs(val);
  if (abs < 0.05) return '0';
  const sign = val < 0 ? UNICODE_MINUS : '';
  if (abs >= 10) {
    return `${sign}${INR_INT_FORMATTER.format(Math.round(abs))}`;
  }
  return `${sign}${INR_ONE_DEC_FORMATTER.format(abs)}`;
}

export function formatAsOfDate(input: string | null | undefined): string | null {
  if (!input || typeof input !== 'string') return null;
  const trimmed = input.trim();
  if (!trimmed) return null;

  const dateOnlyMatch = DATE_ONLY_RE.exec(trimmed);
  let parsed: Date;
  if (dateOnlyMatch) {
    const year = Number(dateOnlyMatch[1]);
    const month = Number(dateOnlyMatch[2]);
    const day = Number(dateOnlyMatch[3]);
    parsed = new Date(`${trimmed}T12:00:00Z`);
    if (
      Number.isNaN(parsed.getTime()) ||
      parsed.getUTCFullYear() !== year ||
      parsed.getUTCMonth() + 1 !== month ||
      parsed.getUTCDate() !== day
    ) {
      return null;
    }
  } else {
    parsed = new Date(trimmed);
    if (Number.isNaN(parsed.getTime())) return null;
  }

  return IST_DATE_FORMATTER.format(parsed);
}
