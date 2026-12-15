import { useCallback, useEffect, useState } from 'react';

export type ResolvedTheme = 'light' | 'dark';
export type ThemePreference = 'light' | 'dark' | 'system';

const STORAGE_KEY = 'color-scheme';

function getSystemTheme(): ResolvedTheme {
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
    return 'dark';
  }
  return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

export function readStoredThemePreference(): ThemePreference {
  try {
    const val = window.localStorage.getItem(STORAGE_KEY);
    if (val === 'light' || val === 'dark') return val;
  } catch {
    // storage unavailable
  }
  return 'system';
}

function readStoredOverride(): ResolvedTheme | null {
  const pref = readStoredThemePreference();
  return pref === 'system' ? null : pref;
}

function syncMetaColorScheme(override: ResolvedTheme | null): void {
  const meta = document.querySelector<HTMLMetaElement>('meta[name="color-scheme"]');
  if (meta) {
    meta.content = override ?? 'light dark';
  }
}

export function useColorScheme(): {
  resolvedTheme: ResolvedTheme;
  themePreference: ThemePreference;
  isSystemFollowing: boolean;
  toggleTheme: () => ThemePreference;
  applyThemePreference: (pref: ThemePreference) => void;
} {
  const [override, setOverride] = useState<ResolvedTheme | null>(() => readStoredOverride());
  const [systemTheme, setSystemTheme] = useState<ResolvedTheme>(() => getSystemTheme());

  const resolvedTheme: ResolvedTheme = override ?? systemTheme;
  const themePreference: ThemePreference = override ?? 'system';

  // Keep <meta name="color-scheme"> synchronized with override
  useEffect(() => {
    syncMetaColorScheme(override);
  }, [override]);

  // Listen to OS prefers-color-scheme changes (never retroactively clear stored override)
  useEffect(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return;
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    const onChange = (e: MediaQueryListEvent) => {
      setSystemTheme(e.matches ? 'dark' : 'light');
    };
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);

  // Stay in sync across browser tabs
  useEffect(() => {
    const onStorage = (e: StorageEvent) => {
      if (e.key !== STORAGE_KEY) return;
      const next = e.newValue === 'light' || e.newValue === 'dark' ? e.newValue : null;
      setOverride(next);
      syncMetaColorScheme(next);
    };
    window.addEventListener('storage', onStorage);
    return () => window.removeEventListener('storage', onStorage);
  }, []);

  const applyThemePreference = useCallback((pref: ThemePreference) => {
    const next: ResolvedTheme | null = pref === 'system' ? null : pref;
    try {
      if (next === null) {
        window.localStorage.removeItem(STORAGE_KEY);
      } else {
        window.localStorage.setItem(STORAGE_KEY, next);
      }
    } catch {
      // ignore storage failure
    }
    setOverride(next);
    syncMetaColorScheme(next);
  }, []);

  // Modern Web Guidance two-state toggle: flip rendered scheme; clear storage if matching OS
  const toggleTheme = useCallback((): ThemePreference => {
    const currentSystem = getSystemTheme();
    const currentRendered: ResolvedTheme = override ?? currentSystem;
    const target: ResolvedTheme = currentRendered === 'dark' ? 'light' : 'dark';

    if (target === currentSystem) {
      applyThemePreference('system');
      return 'system';
    }
    applyThemePreference(target);
    return target;
  }, [override, applyThemePreference]);

  return {
    resolvedTheme,
    themePreference,
    isSystemFollowing: override === null,
    toggleTheme,
    applyThemePreference,
  };
}
