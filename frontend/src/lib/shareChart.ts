import type { Timeframe } from '../types/api';
import { formatPct, formatPrice } from './format';

export interface ShareChartParams {
  symbol: string;
  timeframe: Timeframe;
  lastClose?: number | null;
  changePct?: number | null;
}

export type ShareChartResult = 'shared' | 'copied' | 'cancelled';

export function buildChartShareUrl(symbol: string, timeframe: Timeframe): string {
  const base =
    typeof window !== 'undefined'
      ? `${window.location.origin}${window.location.pathname}`
      : '';
  return `${base}#chart/${encodeURIComponent(symbol)}/${encodeURIComponent(timeframe)}`;
}

function isAbortError(error: unknown): boolean {
  return (
    typeof error === 'object' &&
    error !== null &&
    'name' in error &&
    (error as { name?: unknown }).name === 'AbortError'
  );
}

async function copyTextToClipboard(text: string): Promise<void> {
  if (
    typeof navigator !== 'undefined' &&
    navigator.clipboard &&
    typeof navigator.clipboard.writeText === 'function'
  ) {
    try {
      await navigator.clipboard.writeText(text);
      return;
    } catch {
      // Fall back to execCommand when Clipboard API permission is unavailable.
    }
  }

  if (typeof document === 'undefined' || !document.body) {
    throw new Error('Clipboard is unavailable');
  }

  const textarea = document.createElement('textarea');
  textarea.value = text;
  textarea.setAttribute('readonly', '');
  textarea.style.position = 'fixed';
  textarea.style.top = '-9999px';
  textarea.style.left = '-9999px';
  textarea.style.opacity = '0';
  textarea.style.pointerEvents = 'none';
  document.body.appendChild(textarea);

  const selection = document.getSelection();
  const previousRange =
    selection && selection.rangeCount > 0 ? selection.getRangeAt(0) : null;

  try {
    textarea.focus({ preventScroll: true });
    textarea.select();
    textarea.setSelectionRange(0, textarea.value.length);
    const copied = document.execCommand('copy');
    if (!copied) {
      throw new Error('Clipboard copy failed');
    }
  } finally {
    document.body.removeChild(textarea);
    if (selection) {
      selection.removeAllRanges();
      if (previousRange) {
        selection.addRange(previousRange);
      }
    }
  }
}

export async function shareChartSetup(params: ShareChartParams): Promise<ShareChartResult> {
  const url = buildChartShareUrl(params.symbol, params.timeframe);
  const title = `${params.symbol} (${params.timeframe}) | NiftyPulse`;
  const hasStats =
    typeof params.lastClose === 'number' &&
    Number.isFinite(params.lastClose) &&
    typeof params.changePct === 'number' &&
    Number.isFinite(params.changePct);
  const text = hasStats
    ? `${params.symbol} (${params.timeframe}) · ${formatPrice(params.lastClose)} (${formatPct(params.changePct)}) on NiftyPulse`
    : `${params.symbol} (${params.timeframe}) chart on NiftyPulse`;

  if (typeof navigator !== 'undefined' && typeof navigator.share === 'function') {
    try {
      await navigator.share({ title, text, url });
      return 'shared';
    } catch (error: unknown) {
      if (isAbortError(error)) {
        return 'cancelled';
      }
      // Fall through to clipboard copy on non-abort share failures.
    }
  }

  await copyTextToClipboard(url);
  return 'copied';
}
