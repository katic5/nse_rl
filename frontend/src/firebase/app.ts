import { initializeApp, getApps, getApp, type FirebaseApp } from 'firebase/app';
import { getAuth, type Auth } from 'firebase/auth';
import { getFirestore, type Firestore } from 'firebase/firestore';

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

export const firebaseApp: FirebaseApp | null = isFirebaseConfigured
  ? getApps().length > 0
    ? getApp()
    : initializeApp(firebaseConfig)
  : null;

export const firebaseAuth: Auth | null = firebaseApp ? getAuth(firebaseApp) : null;

// Standard edition (default) database
export const firestoreDb: Firestore | null = firebaseApp ? getFirestore(firebaseApp) : null;
