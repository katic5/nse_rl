import {
  GoogleAuthProvider,
  RecaptchaVerifier,
  createUserWithEmailAndPassword,
  onAuthStateChanged,
  sendPasswordResetEmail,
  signInWithEmailAndPassword,
  signInWithPhoneNumber,
  signInWithPopup,
  signOut,
  updateProfile,
  type Auth,
  type ConfirmationResult,
  type Unsubscribe,
  type User,
} from 'firebase/auth';
import { firebaseAuth } from './app';

export type { ConfirmationResult, User };

function requireAuth(): Auth {
  if (!firebaseAuth) {
    throw new Error('Firebase authentication is not configured in this environment.');
  }
  return firebaseAuth;
}

export function normalizePhoneToE164(raw: string): string {
  const cleaned = raw.replace(/[\s\-()]/g, '').trim();
  if (!cleaned) return '';
  if (cleaned.startsWith('+')) {
    return `+${cleaned.slice(1).replace(/\D/g, '')}`;
  }
  const digits = cleaned.replace(/\D/g, '');
  if (digits.length === 10) {
    return `+91${digits}`;
  }
  if (digits.length === 11 && digits.startsWith('0')) {
    return `+91${digits.slice(1)}`;
  }
  if (digits.length === 12 && digits.startsWith('91')) {
    return `+${digits}`;
  }
  return digits ? `+${digits}` : '';
}

export function isValidE164(phone: string): boolean {
  return /^\+[1-9]\d{7,14}$/.test(phone);
}

export function formatFirebaseAuthError(error: unknown): string {
  const code =
    typeof error === 'object' && error !== null && 'code' in error
      ? String((error as { code?: unknown }).code ?? '')
      : '';

  switch (code) {
    case 'auth/unauthorized-domain':
      return 'This domain is not authorized in Firebase Authentication settings yet.';
    case 'auth/operation-not-allowed':
      return 'This sign-in method is not enabled in the Firebase Console for this project.';
    case 'auth/billing-not-enabled':
      return 'Phone SMS authentication requires a Blaze billing plan in Firebase Console.';
    case 'auth/invalid-credential':
    case 'auth/wrong-password':
    case 'auth/user-not-found':
      return 'Invalid email or password. Check your credentials and try again.';
    case 'auth/email-already-in-use':
      return 'An account with this email already exists. Try signing in instead.';
    case 'auth/weak-password':
      return 'Password must be at least 6 characters long.';
    case 'auth/invalid-email':
      return 'Enter a valid email address.';
    case 'auth/invalid-phone-number':
      return 'Enter a valid phone number in international format (for example +91 98765 43210).';
    case 'auth/invalid-verification-code':
      return 'The 6-digit verification code is incorrect. Please check and try again.';
    case 'auth/code-expired':
      return 'The verification code expired. Request a new code to continue.';
    case 'auth/too-many-requests':
      return 'Too many attempts. Wait a few moments and try again.';
    case 'auth/popup-closed-by-user':
      return 'Sign-in window closed before finishing. Click Continue with Google to retry.';
    case 'auth/popup-blocked':
      return 'Your browser blocked the sign-in popup. Allow popups for this site and retry.';
    case 'auth/network-request-failed':
      return 'Network error while contacting Firebase Authentication. Check your connection.';
    case 'auth/captcha-check-failed':
      return 'Verification check failed. Complete the reCAPTCHA box and try again.';
    default:
      if (error instanceof Error && error.message) {
        return error.message.replace(/^Firebase:\s*/i, '');
      }
      return 'Authentication failed. Please try again.';
  }
}

export async function signInWithGoogle(): Promise<User> {
  const auth = requireAuth();
  const provider = new GoogleAuthProvider();
  provider.setCustomParameters({ prompt: 'select_account' });
  const cred = await signInWithPopup(auth, provider);
  return cred.user;
}

export async function signInWithEmail(email: string, password: string): Promise<User> {
  const auth = requireAuth();
  const cred = await signInWithEmailAndPassword(auth, email.trim(), password);
  return cred.user;
}

export async function signUpWithEmail(
  email: string,
  password: string,
  displayName?: string,
): Promise<User> {
  const auth = requireAuth();
  const cred = await createUserWithEmailAndPassword(auth, email.trim(), password);
  const trimmedName = displayName?.trim();
  if (trimmedName) {
    await updateProfile(cred.user, { displayName: trimmedName });
  }
  return cred.user;
}

export async function requestPasswordReset(email: string): Promise<void> {
  const auth = requireAuth();
  await sendPasswordResetEmail(auth, email.trim());
}

export function createPhoneRecaptcha(
  container: HTMLElement,
  theme: 'light' | 'dark' = 'dark',
  onExpired?: () => void,
): RecaptchaVerifier {
  const auth = requireAuth();
  return new RecaptchaVerifier(auth, container, {
    size: 'normal',
    theme,
    'expired-callback': () => {
      onExpired?.();
    },
  });
}

export async function sendPhoneOtp(
  phoneE164: string,
  verifier: RecaptchaVerifier,
): Promise<ConfirmationResult> {
  const auth = requireAuth();
  return signInWithPhoneNumber(auth, phoneE164, verifier);
}

export async function verifyPhoneOtp(
  confirmation: ConfirmationResult,
  otpCode: string,
): Promise<User> {
  const cred = await confirmation.confirm(otpCode.trim());
  return cred.user;
}

export async function signOutUser(): Promise<void> {
  if (!firebaseAuth) return;
  await signOut(firebaseAuth);
}

export function subscribeAuthState(callback: (user: User | null) => void): Unsubscribe {
  if (!firebaseAuth) {
    queueMicrotask(() => callback(null));
    return () => {};
  }
  return onAuthStateChanged(firebaseAuth, callback);
}

export function getProviderSummary(user: User): string {
  const ids = user.providerData.map((p) => p.providerId);
  if (ids.includes('google.com')) return 'Google account';
  if (ids.includes('phone')) return 'Phone number';
  if (ids.includes('password')) return 'Email and password';
  return 'Firebase account';
}
