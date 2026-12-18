import { useId, useRef, useState } from 'react';
import { Cloud, CloudAlert, LogOut, RefreshCw, UserRound } from 'lucide-react';
import type { User } from 'firebase/auth';
import { getProviderSummary } from '../firebase/config';
import { useAuth } from '../firebase/useAuth';

interface AccountMenuProps {
  snapshotCount: number;
  watchlistCount: number;
  layoutCount: number;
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

export function AccountMenu({ watchlistCount, layoutCount }: AccountMenuProps) {
  const { user, firebaseConfigured, syncState, syncError, openAuthModal, signOut, retryCloudSync } =
    useAuth();
  const popoverId = useId();
  const anchorName = `--acct-anchor-${popoverId.replace(/[^a-zA-Z0-9_-]/g, '')}`;
  const popoverRef = useRef<HTMLDivElement | null>(null);
  const [failedPhotoUrl, setFailedPhotoUrl] = useState<string | null>(null);

  const closePopover = () => {
    const el = popoverRef.current as (HTMLDivElement & { hidePopover?: () => void }) | null;
    if (el && typeof el.hidePopover === 'function') {
      try {
        el.hidePopover();
      } catch {
        // already hidden
      }
    }
  };

  if (!user) {
    return (
      <button
        type="button"
        className="btn-subtle account-trigger"
        onClick={openAuthModal}
        aria-label="Sign in to sync your workspace"
        title={
          firebaseConfigured
            ? 'Sign in with Google, Email, or Phone to sync your watchlist, layouts, and taste profile'
            : 'View cloud sync setup instructions or continue in guest mode'
        }
      >
        <UserRound size={15} aria-hidden="true" />
        <span>Sign in</span>
      </button>
    );
  }

  const shortLabel = getShortLabel(user);
  const initials = getInitials(user);
  const contactLine = user.email ?? user.phoneNumber ?? 'Signed-in account';
  const providerLabel = getProviderSummary(user);

  const statusText =
    syncState === 'synced'
      ? 'Cloud sync active'
      : syncState === 'syncing'
        ? 'Syncing workspace...'
        : 'Cloud sync paused';

  return (
    <>
      <button
        type="button"
        className="account-pill"
        style={{ anchorName } as React.CSSProperties}
        popoverTarget={popoverId}
        aria-label={`Account menu for ${user.displayName ?? contactLine}`}
        title={`${user.displayName ?? contactLine} (${statusText})`}
      >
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
        <span className="account-short-name">{shortLabel}</span>
        <span
          className={`account-status-dot is-${syncState}`}
          aria-hidden="true"
          title={statusText}
        />
      </button>

      <div
        ref={popoverRef}
        id={popoverId}
        className="toolbar-popover account-popover"
        style={{ positionAnchor: anchorName } as React.CSSProperties}
        {...({ popover: 'auto' } as Record<string, string>)}
      >
        <div className="account-popover-head">
          <div className="account-popover-identity">
            <span className="account-popover-name">
              {user.displayName?.trim() || shortLabel}
            </span>
            <span className="account-popover-contact">{contactLine}</span>
            <span className="account-popover-provider">{providerLabel}</span>
          </div>
        </div>

        <div className="account-popover-body">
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
              className="btn-subtle account-popover-action"
              onClick={() => {
                void retryCloudSync();
              }}
            >
              <RefreshCw size={14} aria-hidden="true" />
              <span>Retry cloud sync</span>
            </button>
          )}

          <button
            type="button"
            className="btn-subtle account-popover-action"
            onClick={() => {
              closePopover();
              void signOut();
            }}
          >
            <LogOut size={14} aria-hidden="true" />
            <span>Sign out</span>
          </button>
        </div>
      </div>
    </>
  );
}
