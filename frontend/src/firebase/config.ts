import type { User } from 'firebase/auth';

const env = import.meta.env;

function readEnv(value: string | undefined): string {
  return typeof value === 'string' ? value.trim() : '';
}

export const firebaseConfig = {
  apiKey: readEnv(env.VITE_FIREBASE_API_KEY),
  authDomain: readEnv(env.VITE_FIREBASE_AUTH_DOMAIN),
  projectId: readEnv(env.VITE_FIREBASE_PROJECT_ID),
  storageBucket: readEnv(env.VITE_FIREBASE_STORAGE_BUCKET),
  messagingSenderId: readEnv(env.VITE_FIREBASE_MESSAGING_SENDER_ID),
  appId: readEnv(env.VITE_FIREBASE_APP_ID),
  measurementId: readEnv(env.VITE_FIREBASE_MEASUREMENT_ID),
};

export const isFirebaseConfigured: boolean = Boolean(
  firebaseConfig.apiKey && firebaseConfig.projectId && firebaseConfig.appId,
);

export function getProviderSummary(user: User): string {
  const ids = user.providerData.map((p) => p.providerId);
  if (ids.includes('google.com')) return 'Google account';
  if (ids.includes('phone')) return 'Phone number';
  if (ids.includes('password')) return 'Email and password';
  return 'Firebase account';
}
