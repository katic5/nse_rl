import { useCallback, useEffect, useId, useRef, useState } from 'react';
import {
  Cloud,
  CloudAlert,
  Database,
  LogOut,
  Menu,
  Moon,
  RefreshCw,
  Search,
  Sun,
  UserRound,
  X,
} from 'lucide-react';
import type { User } from 'firebase/auth';
import { getProviderSummary } from '../firebase/config';
import { useAuth } from '../firebase/useAuth';
import { formatDateShort } from '../lib/format';
import type { ResolvedTheme } from '../lib/theme';
import type { HealthResponse } from '../types/api';

export interface MobileHeaderMenuProps {
  resolvedTheme: ResolvedTheme;
  nextThemeLabel: string;
  health: HealthResponse | null;
  syncingBhavcopy: boolean;
  watchlistCount: number;
  layoutCount: number;
  onOpenSearch: () => void;
  onToggleTheme: () => void;
  onSyncBhavcopy: () => void;
}

function getShortLabel(user: User): string {
  if (user.displayName && user.displayName.trim()) {
    return user.displayName.trim().split(/\s+/)[0];
  }
  if (user.email) {
    return user.email.split('@')[0];
  }
  if (user.phoneNumber) {
    return user.phoneNumber.slice(-4);
  }
  return 'Account';
}

function getInitials(user: User): string {
  if (user.displayName && user.displayName.trim()) {
    const parts = user.displayName.trim().split(/\s+/);
    if (parts.length >= 2) return `${parts[0][0]}${parts[1][0]}`.toUpperCase();
    return parts[0].slice(0, 2).toUpperCase();
  }
  if (user.email) {
    return user.email.slice(0, 2).toUpperCase();
  }
  return 'NP';
}

export function MobileHeaderMenu({
  resolvedTheme,
  nextThemeLabel,
  health,
  syncingBhavcopy,
  watchlistCount,
  layoutCount,
  onOpenSearch,
  onToggleTheme,
  onSyncBhavcopy,
}: MobileHeaderMenuProps) {
  const { user, firebaseConfigured, syncState, syncError, openAuthModal, signOut, retryCloudSync } =
    useAuth();
  const popoverId = useId();
  const anchorName = `--mobile-menu-anchor-${popoverId.replace(/[^a-zA-Z0-9_-]/g, '')}`;
  const popoverRef = useRef<HTMLDivElement | null>(null);
  const [menuOpen, setMenuOpen] = useState(false);
  const [failedPhotoUrl, setFailedPhotoUrl] = useState<string | null>(null);

  const closePopover = useCallback(() => {
    const el = popoverRef.current as (HTMLDivElement & { hidePopover?: () => void }) | null;
    if (el && typeof el.hidePopover === 'function') {
      try {
        el.hidePopover();
      } catch {
        // already hidden
      }
    }
  }, []);

  useEffect(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return;
    const mq = window.matchMedia('(min-width: 781px)');
    const onChange = (e: MediaQueryListEvent) => {
      if (e.matches) {
        closePopover();
      }
    };
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, [closePopover]);

  const statusText =
    syncState === 'synced'
      ? 'Cloud sync active'
      : syncState === 'syncing'
        ? 'Syncing workspace...'
        : 'Cloud sync paused';

  const bhavcopyMeta = health
    ? `${health.universe_size} symbols${health.latest_date ? ` · ${formatDateShort(health.latest_date)}` : ''}`
    : 'NSE Universe';

  const shortLabel = user ? getShortLabel(user) : null;
  const initials = user ? getInitials(user) : null;
  const contactLine = user ? (user.email ?? user.phoneNumber ?? 'Signed-in account') : null;
  const providerLabel = user ? getProviderSummary(user) : null;

  return (
    <>
      <button
        type="button"
        className="btn-subtle mobile-menu-trigger"
        style={{ anchorName } as React.CSSProperties}
        popoverTarget={popoverId}
        aria-expanded={menuOpen}
        aria-controls={popoverId}
        aria-label={menuOpen ? 'Close menu' : 'Open menu'}
        title={menuOpen ? 'Close menu' : 'Menu'}
      >
        {menuOpen ? <X size={20} aria-hidden="true" /> : <Menu size={20} aria-hidden="true" />}
      </button>

      <div
        ref={popoverRef}
        id={popoverId}
        className="toolbar-popover mobile-header-popover"
        style={{ positionAnchor: anchorName } as React.CSSProperties}
        {...({ popover: 'auto' } as Record<string, string>)}
        onToggle={(e) => {
          const next = (e.nativeEvent as ToggleEvent).newState === 'open';
          setMenuOpen(next);
        }}
      >
        <div className="mobile-menu-section">
          {user ? (
            <>
              <div className="mobile-menu-profile">
                {user.photoURL && failedPhotoUrl !== user.photoURL ? (
                  <img
                    src={user.photoURL}
                    alt=""
                    className="account-avatar-img"
                    referrerPolicy="no-referrer"
                    onError={() => setFailedPhotoUrl(user.photoURL)}
                  />
                ) : (
                  <span className="account-avatar-initials" aria-hidden="true">
                    {initials}
                  </span>
                )}

                <div className="account-popover-identity">
                  <span className="account-popover-name">
                    {user.displayName?.trim() || shortLabel}
                  </span>
                  <span className="account-popover-contact">{contactLine}</span>
                  <span className="account-popover-provider">{providerLabel}</span>
                </div>

                <span
                  className={`account-status-dot is-${syncState}`}
                  aria-hidden="true"
                  title={statusText}
                />
              </div>

              <div className={`account-sync-row is-${syncState}`}>
                {syncState === 'error' ? (
                  <CloudAlert size={15} aria-hidden="true" />
                ) : (
                  <Cloud size={15} aria-hidden="true" />
                )}
                <div className="account-sync-copy">
                  <span>{statusText}</span>
                  {syncState === 'synced' && (
                    <span className="text-muted num" style={{ fontSize: 'var(--text-sm)' }}>
                      {watchlistCount} watchlisted · {layoutCount} layouts
                    </span>
                  )}
                  {syncState === 'error' && syncError && (
                    <span className="account-sync-err">{syncError}</span>
                  )}
                </div>
              </div>

              {syncState === 'error' && (
                <button
                  type="button"
                  className="mobile-menu-item"
                  onClick={() => {
                    void retryCloudSync();
                  }}
                >
                  <RefreshCw size={17} aria-hidden="true" />
                  <span className="mobile-menu-item-text">
                    <span>Retry cloud sync</span>
                  </span>
                </button>
              )}
            </>
          ) : (
            <button
              type="button"
              className="mobile-menu-item"
              title={
                firebaseConfigured
                  ? 'Sign in with Google, Email, or Phone to sync your watchlist, layouts, and taste profile'
                  : 'View cloud sync setup instructions or continue in guest mode'
              }
              onClick={() => {
                closePopover();
                openAuthModal();
              }}
            >
              <UserRound size={17} aria-hidden="true" />
              <span className="mobile-menu-item-text">
                <span>Sign in</span>
                <span className="mobile-menu-item-meta">Sync watchlist and layouts</span>
              </span>
            </button>
          )}
        </div>

        <hr className="mobile-menu-divider" aria-hidden="true" />

        <div className="mobile-menu-section">
          <button
            type="button"
            className="mobile-menu-item"
            onClick={() => {
              closePopover();
              onOpenSearch();
            }}
          >
            <Search size={17} aria-hidden="true" />
            <span className="mobile-menu-item-text">
              <span>Search NSE 500</span>
              <span className="mobile-menu-item-meta">Stocks &amp; indices</span>
            </span>
          </button>

          <button
            type="button"
            className="mobile-menu-item"
            aria-label={nextThemeLabel}
            onClick={onToggleTheme}
          >
            {resolvedTheme === 'dark' ? (
              <Sun size={17} aria-hidden="true" />
            ) : (
              <Moon size={17} aria-hidden="true" />
            )}
            <span className="mobile-menu-item-text">
              <span>{resolvedTheme === 'dark' ? 'Light mode' : 'Dark mode'}</span>
              <span className="mobile-menu-item-meta">
                {resolvedTheme === 'dark' ? 'Dark active' : 'Light active'}
              </span>
            </span>
          </button>

          <button
            type="button"
            className="mobile-menu-item"
            disabled={syncingBhavcopy}
            onClick={() => {
              closePopover();
              onSyncBhavcopy();
            }}
          >
            {syncingBhavcopy ? (
              <RefreshCw size={17} aria-hidden="true" />
            ) : (
              <Database size={17} aria-hidden="true" />
            )}
            <span className="mobile-menu-item-text">
              <span>{syncingBhavcopy ? 'Syncing Bhavcopy...' : 'Sync Bhavcopy'}</span>
              <span className="mobile-menu-item-meta num">{bhavcopyMeta}</span>
            </span>
          </button>
        </div>

        {user && (
          <>
            <hr className="mobile-menu-divider" aria-hidden="true" />
            <div className="mobile-menu-section">
              <button
                type="button"
                className="mobile-menu-item is-danger"
                onClick={() => {
                  closePopover();
                  void signOut();
                }}
              >
                <LogOut size={17} aria-hidden="true" />
                <span className="mobile-menu-item-text">
                  <span>Sign out</span>
                </span>
              </button>
            </div>
          </>
        )}
      </div>
    </>
  );
}
