import { useCallback, useEffect, useSyncExternalStore } from 'react';
import { api } from '../api/client';
import type { FundamentalRecord } from '../types/api';

export interface UseFundamentalsResult {
  bySymbol: Record<string, FundamentalRecord>;
  loading: boolean;
  error: string | null;
  lastSync: string | null;
  retry: () => void;
}

interface FundamentalsStoreState {
  bySymbol: Record<string, FundamentalRecord>;
  loaded: boolean;
  loading: boolean;
  error: string | null;
  lastSync: string | null;
}

let storeState: FundamentalsStoreState = {
  bySymbol: {},
  loaded: false,
  loading: false,
  error: null,
  lastSync: null,
};

let storeEpoch = 0;
let inFlightPromise: Promise<void> | null = null;
const listeners = new Set<() => void>();

function emitChange(): void {
  for (const listener of listeners) {
    listener();
  }
}

export function clearFundamentalsCache(): void {
  storeEpoch += 1;
  inFlightPromise = null;
  storeState = {
    bySymbol: {},
    loaded: false,
    loading: false,
    error: null,
    lastSync: null,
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
  if (inFlightPromise) {
    return inFlightPromise;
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
      storeState = {
        bySymbol: bundle.items ?? {},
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
      if (inFlightPromise === request) {
        inFlightPromise = null;
      }
      if (requestEpoch === storeEpoch) {
        emitChange();
      }
    });

  inFlightPromise = request;
  return request;
}

export function useFundamentals(enabled: boolean): UseFundamentalsResult {
  const snapshot = useSyncExternalStore(subscribe, getSnapshot, getSnapshot);

  useEffect(() => {
    if (!enabled) return;
    if (snapshot.loaded || snapshot.loading || snapshot.error !== null) return;
    void fetchFundamentalsOnce(false);
  }, [enabled, snapshot.loaded, snapshot.loading, snapshot.error]);

  const retry = useCallback(() => {
    void fetchFundamentalsOnce(true);
  }, []);

  const loading = snapshot.loading || (enabled && !snapshot.loaded && snapshot.error === null);

  return {
    bySymbol: snapshot.bySymbol,
    loading,
    error: snapshot.error,
    lastSync: snapshot.lastSync,
    retry,
  };
}
