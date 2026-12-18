import { createContext, useContext } from 'react';
import type { User } from 'firebase/auth';
import type { CloudUserProfile } from './cloudSession';

export type CloudSyncState = 'guest' | 'syncing' | 'synced' | 'error';
export type AuthPromptReason = 'like' | 'watchlist' | 'engaged';

export interface AuthNotice {
  id: number;
  text: string;
  tone: 'info' | 'success' | 'error';
}

export interface AuthContextValue {
  user: User | null;
  authReady: boolean;
  firebaseConfigured: boolean;
  syncState: CloudSyncState;
  syncError: string | null;
  cloudProfile: CloudUserProfile | null;
  authRevision: number;
  watchlistRevision: number;
  authModalOpen: boolean;
  authPromptReason: AuthPromptReason | null;
  lastNotice: AuthNotice | null;
  openAuthModal: () => void;
  closeAuthModal: () => void;
  promptAuthIfNeeded: (reason: AuthPromptReason) => boolean;
  signOut: () => Promise<void>;
  retryCloudSync: () => Promise<void>;
}

export const AuthContext = createContext<AuthContextValue | null>(null);

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error('useAuth must be used inside AuthProvider.');
  }
  return ctx;
}
