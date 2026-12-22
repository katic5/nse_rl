import { useEffect, useSyncExternalStore } from 'react';

interface StockLogosStoreState {
  manifest: Record<string, string>;
  loaded: boolean;
  failedVersion: number;
}

const EMPTY_MANIFEST: Record<string, string> = {};

let storeState: StockLogosStoreState = {
  manifest: EMPTY_MANIFEST,
  loaded: false,
  failedVersion: 0,
};

let inFlightPromise: Promise<void> | null = null;
const failedSymbols = new Set<string>();
const listeners = new Set<() => void>();

function emitChange(): void {
  for (const listener of listeners) {
    listener();
  }
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

function getSnapshot(): StockLogosStoreState {
  return storeState;
}

function logosBaseUrl(): string {
  const base = import.meta.env.BASE_URL || '/';
  const normalized = base.endsWith('/') ? base : `${base}/`;
  return `${normalized}logos`;
}

function normalizeSymbolKey(symbol: string): string {
  return symbol.trim().toUpperCase();
}

function extractManifestMap(raw: unknown): Record<string, string> {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return EMPTY_MANIFEST;
  }
  const obj = raw as Record<string, unknown>;
  const candidate =
    obj.items && typeof obj.items === 'object' && !Array.isArray(obj.items)
      ? (obj.items as Record<string, unknown>)
      : obj.logos && typeof obj.logos === 'object' && !Array.isArray(obj.logos)
        ? (obj.logos as Record<string, unknown>)
        : obj;

  const out: Record<string, string> = {};
  for (const [key, val] of Object.entries(candidate)) {
    if (typeof val === 'string' && val.trim().length > 0) {
      out[normalizeSymbolKey(key)] = val.trim();
    }
  }
  return out;
}

interface NiftyPreloads {
  logosManifest?: Promise<unknown>;
}

function consumePreloadedManifest(): Promise<unknown> | null {
  if (typeof window === 'undefined') return null;
  const preloads = (window as Window & { __NIFTY_PRELOADS__?: NiftyPreloads }).__NIFTY_PRELOADS__;
  const pending = preloads?.logosManifest;
  if (!pending) return null;
  delete preloads.logosManifest;
  return pending;
}

function fetchManifestFromNetwork(): Promise<Record<string, string>> {
  return fetch(`${logosBaseUrl()}/manifest.json`)
    .then(async (res) => {
      if (!res.ok) return EMPTY_MANIFEST;
      const contentType = (res.headers.get('content-type') ?? '').toLowerCase();
      if (contentType.includes('text/html')) return EMPTY_MANIFEST;
      const parsed: unknown = await res.json();
      return extractManifestMap(parsed);
    })
    .catch(() => EMPTY_MANIFEST);
}

function loadManifestOnce(): Promise<void> {
  if (storeState.loaded) {
    return Promise.resolve();
  }
  if (inFlightPromise) {
    return inFlightPromise;
  }

  const preloaded = consumePreloadedManifest();
  const manifestPromise = preloaded
    ? preloaded
        .then((raw) => {
          if (raw && typeof raw === 'object') {
            return extractManifestMap(raw);
          }
          return fetchManifestFromNetwork();
        })
        .catch(() => fetchManifestFromNetwork())
    : fetchManifestFromNetwork();

  const request = manifestPromise
    .then((manifest) => {
      storeState = {
        ...storeState,
        manifest,
        loaded: true,
      };
      emitChange();
    })
    .finally(() => {
      if (inFlightPromise === request) {
        inFlightPromise = null;
      }
    });

  inFlightPromise = request;
  return request;
}

export function prefetchStockLogos(): void {
  if (typeof window === 'undefined') return;
  void loadManifestOnce();
}

export function markStockLogoFailed(symbol: string): void {
  const key = normalizeSymbolKey(symbol);
  if (!key || failedSymbols.has(key)) return;
  failedSymbols.add(key);
  storeState = {
    ...storeState,
    failedVersion: storeState.failedVersion + 1,
  };
  emitChange();
}

export function useStockLogoUrl(symbol: string | null | undefined): string | null {
  const snapshot = useSyncExternalStore(subscribe, getSnapshot, getSnapshot);

  useEffect(() => {
    if (!symbol || snapshot.loaded) return;
    void loadManifestOnce();
  }, [symbol, snapshot.loaded]);

  if (!symbol) return null;
  const key = normalizeSymbolKey(symbol);
  if (!key || failedSymbols.has(key)) return null;

  const filename = snapshot.manifest[key];
  if (!filename) return null;

  const encodedPath = filename
    .split('/')
    .map((segment) => encodeURIComponent(segment))
    .join('/');
  return `${logosBaseUrl()}/${encodedPath}`;
}
