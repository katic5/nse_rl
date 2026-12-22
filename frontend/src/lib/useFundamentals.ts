import { useCallback, useEffect, useSyncExternalStore } from 'react';
import { api } from '../api/client';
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
  financialsLoaded: boolean;
  financialsLoading: boolean;
  financialsError: string | null;
  financialsLastSync: string | null;
}

let storeState: FundamentalsStoreState = {
  bySymbol: {},
  loaded: false,
  loading: false,
  error: null,
  lastSync: null,
  financialsBySymbol: {},
  financialsLoaded: false,
  financialsLoading: false,
  financialsError: null,
  financialsLastSync: null,
};

let storeEpoch = 0;
let inFlightFundamentals: Promise<void> | null = null;
let inFlightFinancials: Promise<void> | null = null;
const listeners = new Set<() => void>();

function emitChange(): void {
  for (const listener of listeners) {
    listener();
  }
}

export function clearFundamentalsCache(): void {
  storeEpoch += 1;
  inFlightFundamentals = null;
  inFlightFinancials = null;
  storeState = {
    bySymbol: {},
    loaded: false,
    loading: false,
    error: null,
    lastSync: null,
    financialsBySymbol: {},
    financialsLoaded: false,
    financialsLoading: false,
    financialsError: null,
    financialsLastSync: null,
  };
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
      let embeddedAdded = false;
      for (const [sym, rec] of Object.entries(items)) {
        if (rec?.statements && !mergedFinancials[sym]) {
          if (!embeddedAdded) {
            mergedFinancials = { ...mergedFinancials };
            embeddedAdded = true;
          }
          mergedFinancials[sym] = rec.statements;
        }
      }
      storeState = {
        ...storeState,
        bySymbol: items,
        financialsBySymbol: mergedFinancials,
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

function fetchFinancialsOnce(force = false): Promise<void> {
  if (!force && storeState.financialsLoaded) {
    return Promise.resolve();
  }
  if (inFlightFinancials) {
    return inFlightFinancials;
  }

  storeState = {
    ...storeState,
    financialsLoading: true,
    financialsError: null,
  };
  emitChange();

  const requestEpoch = storeEpoch;
  const request = api
    .getAllFinancials()
    .then((bundle) => {
      if (requestEpoch !== storeEpoch) return;
      storeState = {
        ...storeState,
        financialsBySymbol: {
          ...storeState.financialsBySymbol,
          ...(bundle.items ?? {}),
        },
        financialsLoaded: true,
        financialsLoading: false,
        financialsError: null,
        financialsLastSync: bundle.financials_last_sync ?? null,
      };
    })
    .catch((err: unknown) => {
      if (requestEpoch !== storeEpoch) return;
      // Non-fatal: snapshot cards still render cleanly if financials.json / /api/financials is unavailable
      const message =
        err instanceof Error ? err.message : 'Unable to load financial statements';
      storeState = {
        ...storeState,
        financialsLoading: false,
        financialsError: message,
      };
    })
    .finally(() => {
      if (inFlightFinancials === request) {
        inFlightFinancials = null;
      }
      if (requestEpoch === storeEpoch) {
        emitChange();
      }
    });

  inFlightFinancials = request;
  return request;
}

export function useFundamentals(enabled: boolean): UseFundamentalsResult {
  const snapshot = useSyncExternalStore(subscribe, getSnapshot, getSnapshot);

  useEffect(() => {
    if (!enabled) return;
    if (!snapshot.loaded && !snapshot.loading && snapshot.error === null) {
      void fetchFundamentalsOnce(false);
    }
    if (
      !snapshot.financialsLoaded &&
      !snapshot.financialsLoading &&
      snapshot.financialsError === null
    ) {
      void fetchFinancialsOnce(false);
    }
  }, [
    enabled,
    snapshot.loaded,
    snapshot.loading,
    snapshot.error,
    snapshot.financialsLoaded,
    snapshot.financialsLoading,
    snapshot.financialsError,
  ]);

  const retry = useCallback(() => {
    if (!storeState.loaded || storeState.error !== null) {
      void fetchFundamentalsOnce(true);
    }
    if (!storeState.financialsLoaded || storeState.financialsError !== null) {
      void fetchFinancialsOnce(true);
    }
  }, []);

  const loading =
    snapshot.loading || (enabled && !snapshot.loaded && snapshot.error === null);
  const financialsLoading =
    snapshot.financialsLoading ||
    (enabled && !snapshot.financialsLoaded && snapshot.financialsError === null);

  return {
    bySymbol: snapshot.bySymbol,
    financialsBySymbol: snapshot.financialsBySymbol,
    loading,
    financialsLoading,
    error: snapshot.error,
    financialsError: snapshot.financialsError,
    lastSync: snapshot.lastSync,
    financialsLastSync: snapshot.financialsLastSync,
    retry,
  };
}
