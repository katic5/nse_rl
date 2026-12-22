import { useCallback, useEffect, useSyncExternalStore } from 'react';
import { api } from '../api/client';
import { prefetchStockLogos } from './useStockLogos';
import type { FinancialStatementsRecord, FundamentalRecord } from '../types/api';

export interface UseFundamentalsResult {
  bySymbol: Record<string, FundamentalRecord>;
  financialsBySymbol: Record<string, FinancialStatementsRecord>;
  loading: boolean;
  financialsLoading: boolean;
  error: string | null;
  financialsError: string | null;
  lastSync: string | null;
  financialsLastSync: string | null;
  retry: () => void;
}

interface FundamentalsStoreState {
  bySymbol: Record<string, FundamentalRecord>;
  loaded: boolean;
  loading: boolean;
  error: string | null;
  lastSync: string | null;
  financialsBySymbol: Record<string, FinancialStatementsRecord>;
  loadedFinancialsKeys: ReadonlySet<string>;
  loadingFinancialsKeys: ReadonlySet<string>;
  financialsErrors: Record<string, string>;
  financialsLastSync: string | null;
}

function createInitialState(): FundamentalsStoreState {
  return {
    bySymbol: {},
    loaded: false,
    loading: false,
    error: null,
    lastSync: null,
    financialsBySymbol: {},
    loadedFinancialsKeys: new Set<string>(),
    loadingFinancialsKeys: new Set<string>(),
    financialsErrors: {},
    financialsLastSync: null,
  };
}

let storeState: FundamentalsStoreState = createInitialState();

let storeEpoch = 0;
let inFlightFundamentals: Promise<void> | null = null;
const inFlightFinancialsByKey = new Map<string, Promise<void>>();
const listeners = new Set<() => void>();

function normalizeSymbolKey(symbol: string | null | undefined): string {
  return (symbol ?? '').trim().toUpperCase();
}

function isDataSaverOrSlowConnection(): boolean {
  if (typeof navigator === 'undefined') return false;
  const conn = (
    navigator as Navigator & {
      connection?: {
        saveData?: boolean;
        effectiveType?: string;
        downlink?: number;
        rtt?: number;
      };
    }
  ).connection;
  if (!conn) return false;
  if (conn.saveData) return true;
  const eff = (conn.effectiveType ?? '').toLowerCase();
  if (eff === 'slow-2g' || eff === '2g' || eff === '3g') return true;
  if (typeof conn.downlink === 'number' && conn.downlink > 0 && conn.downlink < 3) return true;
  if (typeof conn.rtt === 'number' && conn.rtt >= 120) return true;
  return false;
}

function emitChange(): void {
  for (const listener of listeners) {
    listener();
  }
}

export function clearFundamentalsCache(): void {
  storeEpoch += 1;
  inFlightFundamentals = null;
  inFlightFinancialsByKey.clear();
  storeState = createInitialState();
  emitChange();
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

function getSnapshot(): FundamentalsStoreState {
  return storeState;
}

function fetchFundamentalsOnce(force = false): Promise<void> {
  if (!force && storeState.loaded) {
    return Promise.resolve();
  }
  if (inFlightFundamentals) {
    return inFlightFundamentals;
  }

  storeState = {
    ...storeState,
    loading: true,
    error: null,
  };
  emitChange();

  const requestEpoch = storeEpoch;
  const request = api
    .getAllFundamentals()
    .then((bundle) => {
      if (requestEpoch !== storeEpoch) return;
      const items = bundle.items ?? {};
      // Hydrate any embedded statements if the bundle included them
      let mergedFinancials = storeState.financialsBySymbol;
      let mergedLoadedKeys = storeState.loadedFinancialsKeys;
      let embeddedAdded = false;
      for (const [sym, rec] of Object.entries(items)) {
        if (rec?.statements && !mergedFinancials[sym]) {
          if (!embeddedAdded) {
            mergedFinancials = { ...mergedFinancials };
            mergedLoadedKeys = new Set(mergedLoadedKeys);
            embeddedAdded = true;
          }
          mergedFinancials[sym] = rec.statements;
          (mergedLoadedKeys as Set<string>).add(normalizeSymbolKey(sym));
        }
      }
      storeState = {
        ...storeState,
        bySymbol: items,
        financialsBySymbol: mergedFinancials,
        loadedFinancialsKeys: mergedLoadedKeys,
        loaded: true,
        loading: false,
        error: null,
        lastSync: bundle.fundamentals_last_sync ?? null,
      };
    })
    .catch((err: unknown) => {
      if (requestEpoch !== storeEpoch) return;
      const message =
        err instanceof Error ? err.message : 'Unable to load fundamental data';
      storeState = {
        ...storeState,
        loading: false,
        error: message,
      };
    })
    .finally(() => {
      if (inFlightFundamentals === request) {
        inFlightFundamentals = null;
      }
      if (requestEpoch === storeEpoch) {
        emitChange();
      }
    });

  inFlightFundamentals = request;
  return request;
}

function fetchFinancialsForSymbolOnce(symbol: string, force = false): Promise<void> {
  const key = normalizeSymbolKey(symbol);
  if (!key) return Promise.resolve();

  if (!force && storeState.loadedFinancialsKeys.has(key)) {
    return Promise.resolve();
  }
  const existing = inFlightFinancialsByKey.get(key);
  if (existing) {
    return existing;
  }

  const nextLoading = new Set(storeState.loadingFinancialsKeys);
  nextLoading.add(key);
  const nextErrors = { ...storeState.financialsErrors };
  delete nextErrors[key];

  storeState = {
    ...storeState,
    loadingFinancialsKeys: nextLoading,
    financialsErrors: nextErrors,
  };
  emitChange();

  const requestEpoch = storeEpoch;
  const request = api
    .getFinancials(symbol)
    .then((record) => {
      if (requestEpoch !== storeEpoch) return;
      const updatedLoading = new Set(storeState.loadingFinancialsKeys);
      updatedLoading.delete(key);
      const updatedLoaded = new Set(storeState.loadedFinancialsKeys);
      updatedLoaded.add(key);

      let updatedFinancials = storeState.financialsBySymbol;
      if (record) {
        updatedFinancials = {
          ...storeState.financialsBySymbol,
          [symbol]: record,
          [key]: record,
        };
      }

      storeState = {
        ...storeState,
        financialsBySymbol: updatedFinancials,
        loadedFinancialsKeys: updatedLoaded,
        loadingFinancialsKeys: updatedLoading,
        financialsLastSync: record?.updated_at ?? storeState.financialsLastSync,
      };
    })
    .catch((err: unknown) => {
      if (requestEpoch !== storeEpoch) return;
      const updatedLoading = new Set(storeState.loadingFinancialsKeys);
      updatedLoading.delete(key);
      const message =
        err instanceof Error ? err.message : 'Unable to load financial statements';
      storeState = {
        ...storeState,
        loadingFinancialsKeys: updatedLoading,
        financialsErrors: {
          ...storeState.financialsErrors,
          [key]: message,
        },
      };
    })
    .finally(() => {
      if (inFlightFinancialsByKey.get(key) === request) {
        inFlightFinancialsByKey.delete(key);
      }
      if (requestEpoch === storeEpoch) {
        emitChange();
      }
    });

  inFlightFinancialsByKey.set(key, request);
  return request;
}

export function prefetchFinancialsSymbol(symbol: string | null | undefined): void {
  const key = normalizeSymbolKey(symbol);
  if (!key || storeState.loadedFinancialsKeys.has(key) || inFlightFinancialsByKey.has(key)) {
    return;
  }
  api.prefetchFinancialsForSymbol(symbol!.trim());
}

export function prefetchFundamentalTabData(initialSymbol?: string | null): void {
  prefetchStockLogos();
  if (!storeState.loaded && !inFlightFundamentals) {
    api.prefetchFundamentals();
  }
  if (initialSymbol) {
    prefetchFinancialsSymbol(initialSymbol);
  }
}

export function useFundamentals(
  enabled: boolean,
  activeSymbol?: string | null,
  prefetchSymbols?: readonly string[],
): UseFundamentalsResult {
  const snapshot = useSyncExternalStore(subscribe, getSnapshot, getSnapshot);
  const activeKey = normalizeSymbolKey(activeSymbol);
  const prefetchKey = prefetchSymbols ? prefetchSymbols.join('|') : '';

  // Load fundamentals snapshot map once when Fundamental tab is active
  useEffect(() => {
    if (!enabled) return;
    if (!snapshot.loaded && !snapshot.loading && snapshot.error === null) {
      void fetchFundamentalsOnce(false);
    }
  }, [enabled, snapshot.loaded, snapshot.loading, snapshot.error]);

  // Load ONLY the active stock's sharded financial statements (~12 KB gz)
  useEffect(() => {
    if (!enabled || !activeSymbol || !activeKey) return;
    if (
      !snapshot.loadedFinancialsKeys.has(activeKey) &&
      !snapshot.loadingFinancialsKeys.has(activeKey) &&
      !snapshot.financialsErrors[activeKey]
    ) {
      void fetchFinancialsForSymbolOnce(activeSymbol, false);
    }
  }, [
    enabled,
    activeSymbol,
    activeKey,
    snapshot.loadedFinancialsKeys,
    snapshot.loadingFinancialsKeys,
    snapshot.financialsErrors,
  ]);

  // Quietly prefetch next/previous stocks' financial shards on idle once active stock settles
  const activeFinancialsDone = !activeKey || snapshot.loadedFinancialsKeys.has(activeKey);
  useEffect(() => {
    if (!enabled || !activeFinancialsDone || !prefetchKey) return;
    if (isDataSaverOrSlowConnection()) return;

    const candidates = prefetchKey
      .split('|')
      .map((s) => s.trim())
      .filter((s) => {
        const k = normalizeSymbolKey(s);
        return Boolean(k) && !storeState.loadedFinancialsKeys.has(k);
      })
      .slice(0, 2);

    if (candidates.length === 0) return;

    let idleHandle: number | null = null;
    let timerHandle: number | null = null;
    const win = window as Window & {
      requestIdleCallback?: (cb: () => void, opts?: { timeout?: number }) => number;
      cancelIdleCallback?: (id: number) => void;
    };

    const run = () => {
      for (const sym of candidates) {
        prefetchFinancialsSymbol(sym);
      }
    };

    if (typeof win.requestIdleCallback === 'function') {
      idleHandle = win.requestIdleCallback(run, { timeout: 1500 });
    } else {
      timerHandle = window.setTimeout(run, 250);
    }

    return () => {
      if (idleHandle !== null && typeof win.cancelIdleCallback === 'function') {
        win.cancelIdleCallback(idleHandle);
      }
      if (timerHandle !== null) {
        window.clearTimeout(timerHandle);
      }
    };
  }, [enabled, activeFinancialsDone, prefetchKey]);

  const retry = useCallback(() => {
    if (!storeState.loaded || storeState.error !== null) {
      void fetchFundamentalsOnce(true);
    }
    if (activeSymbol && activeKey) {
      if (!storeState.loadedFinancialsKeys.has(activeKey) || storeState.financialsErrors[activeKey]) {
        void fetchFinancialsForSymbolOnce(activeSymbol, true);
      }
    }
  }, [activeSymbol, activeKey]);

  const loading =
    snapshot.loading || (enabled && !snapshot.loaded && snapshot.error === null);
  const financialsError = activeKey ? (snapshot.financialsErrors[activeKey] ?? null) : null;
  const financialsLoading =
    enabled &&
    Boolean(activeKey) &&
    (snapshot.loadingFinancialsKeys.has(activeKey) ||
      (!snapshot.loadedFinancialsKeys.has(activeKey) && financialsError === null));

  return {
    bySymbol: snapshot.bySymbol,
    financialsBySymbol: snapshot.financialsBySymbol,
    loading,
    financialsLoading,
    error: snapshot.error,
    financialsError,
    lastSync: snapshot.lastSync,
    financialsLastSync: snapshot.financialsLastSync,
    retry,
  };
}
