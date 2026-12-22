import { useCallback, useEffect, useState } from 'react';

export type ResolvedTheme = 'light' | 'dark';
export type ThemePreference = 'light' | 'dark' | 'system';

const STORAGE_KEY = 'color-scheme';

function normalizeStoredTheme(raw: string | null | undefined): ResolvedTheme {
  return raw === 'dark' ? 'dark' : 'light';
}

export function readStoredThemePreference(): ThemePreference {
  try {
    const val = window.localStorage.getItem(STORAGE_KEY);
    if (val === 'dark') return 'dark';
  } catch {
    // storage unavailable
  }
  return 'light';
}

function syncDocumentTheme(theme: ResolvedTheme): void {
  if (typeof document === 'undefined') return;
  document.documentElement.dataset.theme = theme;
  const meta = document.querySelector<HTMLMetaElement>('meta[name="color-scheme"]');
  if (meta) {
    meta.content = theme;
  }
}

export function useColorScheme(): {
  resolvedTheme: ResolvedTheme;
  themePreference: ThemePreference;
  isSystemFollowing: boolean;
  toggleTheme: () => ThemePreference;
  applyThemePreference: (pref: ThemePreference) => void;
} {
  const [theme, setTheme] = useState<ResolvedTheme>(() =>
    readStoredThemePreference() === 'dark' ? 'dark' : 'light',
  );

  // Keep <html data-theme> and <meta name="color-scheme"> synchronized
  useEffect(() => {
    syncDocumentTheme(theme);
  }, [theme]);

  // Stay in sync across browser tabs
  useEffect(() => {
    const onStorage = (e: StorageEvent) => {
      if (e.key !== STORAGE_KEY) return;
      const next = normalizeStoredTheme(e.newValue);
      setTheme(next);
      syncDocumentTheme(next);
    };
    window.addEventListener('storage', onStorage);
    return () => window.removeEventListener('storage', onStorage);
  }, []);

  const applyThemePreference = useCallback((pref: ThemePreference) => {
    const next: ResolvedTheme = pref === 'dark' ? 'dark' : 'light';
    try {
      window.localStorage.setItem(STORAGE_KEY, next);
    } catch {
      // ignore storage failure
    }
    setTheme(next);
    syncDocumentTheme(next);
  }, []);

  const toggleTheme = useCallback((): ThemePreference => {
    const target: ResolvedTheme = theme === 'dark' ? 'light' : 'dark';
    applyThemePreference(target);
    return target;
  }, [theme, applyThemePreference]);

  return {
    resolvedTheme: theme,
    themePreference: theme,
    isSystemFollowing: false,
    toggleTheme,
    applyThemePreference,
  };
}
