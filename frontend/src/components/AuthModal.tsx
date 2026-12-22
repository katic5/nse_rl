import { useCallback, useEffect, useId, useRef, useState } from 'react';
import { Mail, Phone, X } from 'lucide-react';
import type { ConfirmationResult, RecaptchaVerifier } from 'firebase/auth';
import {
  createPhoneRecaptcha,
  formatFirebaseAuthError,
  isValidE164,
  normalizePhoneToE164,
  requestPasswordReset,
  sendPhoneOtp,
  signInWithEmail,
  signInWithGoogle,
  signUpWithEmail,
  verifyPhoneOtp,
} from '../firebase/auth';
import { useAuth, type AuthPromptReason } from '../firebase/useAuth';
import type { ResolvedTheme } from '../lib/theme';
import '../styles/auth-modal.css';

interface AuthModalProps {
  theme: ResolvedTheme;
}

type AuthMethod = 'email' | 'phone';
type EmailMode = 'signin' | 'signup' | 'reset';
type PhoneStep = 'enter_phone' | 'enter_otp';

const AUTH_INTRO_BY_REASON: Record<AuthPromptReason, string> = {
  like: 'Sign in or create an account to save your liked setups and sync your taste profile across devices.',
  watchlist:
    'Sign in or create an account to save your watchlist and access it across devices.',
  engaged:
    'Enjoying NiftyPulse? Sign in or create an account to save your watchlist, liked setups, and layouts across devices.',
};

const DEFAULT_AUTH_INTRO =
  'Sync your watchlist, taste profile, custom layouts, and theme across devices.';

function GoogleGlyph() {
  return (
    <svg width="17" height="17" viewBox="0 0 24 24" aria-hidden="true">
      <path
        fill="#4285F4"
        d="M23.49 12.27c0-.79-.07-1.55-.2-2.27H12v4.3h6.44a5.5 5.5 0 0 1-2.39 3.61v3h3.87c2.26-2.08 3.57-5.15 3.57-8.64Z"
      />
      <path
        fill="#34A853"
        d="M12 24c3.24 0 5.96-1.07 7.95-2.9l-3.87-3c-1.07.72-2.44 1.15-4.08 1.15-3.14 0-5.8-2.12-6.75-4.97H1.25v3.1A12 12 0 0 0 12 24Z"
      />
      <path
        fill="#FBBC05"
        d="M5.25 14.28A7.2 7.2 0 0 1 4.87 12c0-.79.14-1.56.38-2.28v-3.1H1.25A12 12 0 0 0 0 12c0 1.94.46 3.77 1.25 5.38l4-3.1Z"
      />
      <path
        fill="#EA4335"
        d="M12 4.75c1.76 0 3.35.61 4.59 1.8l3.44-3.44C17.95 1.18 15.23 0 12 0A12 12 0 0 0 1.25 6.62l4 3.1C6.2 6.87 8.86 4.75 12 4.75Z"
      />
    </svg>
  );
}

export function AuthModal({ theme }: AuthModalProps) {
  const { authModalOpen, authPromptReason, closeAuthModal, firebaseConfigured } = useAuth();

  const titleId = useId();
  const nameId = useId();
  const emailId = useId();
  const passwordId = useId();
  const phoneId = useId();
  const otpId = useId();

  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const recaptchaSlotRef = useRef<HTMLDivElement | null>(null);
  const recaptchaVerifierRef = useRef<RecaptchaVerifier | null>(null);
  const confirmationRef = useRef<ConfirmationResult | null>(null);

  const [method, setMethod] = useState<AuthMethod>('email');
  const [emailMode, setEmailMode] = useState<EmailMode>('signin');
  const [phoneStep, setPhoneStep] = useState<PhoneStep>('enter_phone');

  const [displayName, setDisplayName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [phoneInput, setPhoneInput] = useState('');
  const [sentPhoneE164, setSentPhoneE164] = useState('');
  const [otpCode, setOtpCode] = useState('');

  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [infoMsg, setInfoMsg] = useState<string | null>(null);

  const clearRecaptcha = useCallback(() => {
    const verifier = recaptchaVerifierRef.current;
    recaptchaVerifierRef.current = null;
    if (verifier) {
      try {
        verifier.clear();
      } catch {
        // ignore teardown errors
      }
    }
    if (recaptchaSlotRef.current) {
      recaptchaSlotRef.current.innerHTML = '';
    }
  }, []);

  const resetMessages = useCallback(() => {
    setErrorMsg(null);
    setInfoMsg(null);
  }, []);

  // Sync authModalOpen with native showModal() / close()
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (authModalOpen) {
      resetMessages();
      setPassword('');
      setOtpCode('');
      setPhoneStep('enter_phone');
      confirmationRef.current = null;
      if (!dialog.open) {
        dialog.showModal();
      }
    } else {
      clearRecaptcha();
      if (dialog.open) {
        dialog.close();
      }
    }
  }, [authModalOpen, clearRecaptcha, resetMessages]);

  // Safari fallback for closedby="any" light dismiss (Modern Web Guidance)
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog || 'closedBy' in HTMLDialogElement.prototype) return;

    const isOutside = (e: PointerEvent) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };

    let pressedOutside = false;
    const onPointerDown = (e: PointerEvent) => {
      pressedOutside = isOutside(e);
    };
    const onPointerUp = (e: PointerEvent) => {
      if (pressedOutside && isOutside(e)) {
        dialog.close();
      }
      pressedOutside = false;
    };

    dialog.addEventListener('pointerdown', onPointerDown);
    dialog.addEventListener('pointerup', onPointerUp);
    return () => {
      dialog.removeEventListener('pointerdown', onPointerDown);
      dialog.removeEventListener('pointerup', onPointerUp);
    };
  }, []);

  // Mount and cleanly tear down Firebase Phone reCAPTCHA widget when on Phone entry step
  useEffect(() => {
    if (!firebaseConfigured || !authModalOpen || method !== 'phone' || phoneStep !== 'enter_phone') {
      clearRecaptcha();
      return;
    }

    const slot = recaptchaSlotRef.current;
    if (!slot) return;

    let cancelled = false;
    slot.innerHTML = '';
    const host = document.createElement('div');
    slot.appendChild(host);

    const verifier = createPhoneRecaptcha(host, theme, () => {
      if (!cancelled) {
        setInfoMsg('Verification check expired. Complete the box again to send a code.');
      }
    });
    recaptchaVerifierRef.current = verifier;

    void verifier.render().catch((err: unknown) => {
      if (cancelled) return;
      setErrorMsg(formatFirebaseAuthError(err));
    });

    return () => {
      cancelled = true;
      try {
        verifier.clear();
      } catch {
        // ignore teardown errors
      }
      if (recaptchaVerifierRef.current === verifier) {
        recaptchaVerifierRef.current = null;
      }
      slot.innerHTML = '';
    };
  }, [firebaseConfigured, authModalOpen, method, phoneStep, theme, clearRecaptcha]);

  const handleGoogleSignIn = async () => {
    resetMessages();
    setBusyAction('google');
    try {
      await signInWithGoogle();
      closeAuthModal();
    } catch (err) {
      setErrorMsg(formatFirebaseAuthError(err));
    } finally {
      setBusyAction(null);
    }
  };

  const handleEmailSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    resetMessages();

    const trimmedEmail = email.trim();
    if (!trimmedEmail) {
      setErrorMsg('Enter your email address.');
      return;
    }

    if (emailMode === 'reset') {
      setBusyAction('email');
      try {
        await requestPasswordReset(trimmedEmail);
        setInfoMsg(`Sent a password reset link to ${trimmedEmail}. Check your inbox.`);
      } catch (err) {
        setErrorMsg(formatFirebaseAuthError(err));
      } finally {
        setBusyAction(null);
      }
      return;
    }

    if (password.length < 6) {
      setErrorMsg('Password must be at least 6 characters long.');
      return;
    }

    setBusyAction('email');
    try {
      if (emailMode === 'signup') {
        await signUpWithEmail(trimmedEmail, password, displayName);
      } else {
        await signInWithEmail(trimmedEmail, password);
      }
      closeAuthModal();
    } catch (err) {
      setErrorMsg(formatFirebaseAuthError(err));
    } finally {
      setBusyAction(null);
    }
  };

  const handleSendPhoneOtp = async (e: React.FormEvent) => {
    e.preventDefault();
    resetMessages();

    const normalized = normalizePhoneToE164(phoneInput);
    if (!isValidE164(normalized)) {
      setErrorMsg(
        'Enter a valid phone number with country code (for example +91 98765 43210).',
      );
      return;
    }

    const verifier = recaptchaVerifierRef.current;
    if (!verifier) {
      setErrorMsg('Verification widget is still loading. Wait a moment and retry.');
      return;
    }

    setBusyAction('phone-send');
    try {
      const confirmation = await sendPhoneOtp(normalized, verifier);
      confirmationRef.current = confirmation;
      setSentPhoneE164(normalized);
      setOtpCode('');
      setPhoneStep('enter_otp');
      setInfoMsg(`Verification code sent to ${normalized}.`);
    } catch (err) {
      setErrorMsg(formatFirebaseAuthError(err));
    } finally {
      setBusyAction(null);
    }
  };

  const handleVerifyOtp = async (e: React.FormEvent) => {
    e.preventDefault();
    resetMessages();

    const confirmation = confirmationRef.current;
    if (!confirmation) {
      setPhoneStep('enter_phone');
      setErrorMsg('Session expired. Request a fresh verification code.');
      return;
    }

    const digits = otpCode.replace(/\D/g, '');
    if (digits.length < 6) {
      setErrorMsg('Enter the 6-digit verification code sent by SMS.');
      return;
    }

    setBusyAction('phone-verify');
    try {
      await verifyPhoneOtp(confirmation, digits);
      closeAuthModal();
    } catch (err) {
      setErrorMsg(formatFirebaseAuthError(err));
    } finally {
      setBusyAction(null);
    }
  };

  const isBusy = busyAction !== null;
  const authIntro = authPromptReason ? AUTH_INTRO_BY_REASON[authPromptReason] : DEFAULT_AUTH_INTRO;

  return (
    <dialog
      ref={dialogRef}
      className="modal-dialog auth-dialog"
      aria-labelledby={titleId}
      onClose={() => {
        if (dialogRef.current) dialogRef.current.returnValue = '';
        clearRecaptcha();
        closeAuthModal();
      }}
      {...({ closedby: 'any' } as Record<string, string>)}
    >
      <div className="modal-header">
        <h1 id={titleId} className="modal-title">
          Sign in or sign up
        </h1>
        <button
          type="button"
          className="btn-subtle btn-icon-only"
          aria-label="Close sign in or sign up dialog"
          onClick={() => dialogRef.current?.close()}
        >
          <X size={16} aria-hidden="true" />
        </button>
      </div>

      <div className="modal-body auth-body">
        {!firebaseConfigured ? (
          <>
            <div className="auth-alert info" role="status">
              Firebase authentication is not configured in this environment. Copy{' '}
              <code>frontend/.env.example</code> to <code>frontend/.env.local</code> to enable
              cloud sync.
            </div>
            <p className="auth-intro">
              Guest mode works without sign-in and stores your watchlist, layouts, and taste
              feedback locally on this device.
            </p>
            <button
              type="button"
              className="btn-primary auth-submit"
              onClick={() => dialogRef.current?.close()}
            >
              Continue in guest mode
            </button>
          </>
        ) : (
          <>
            <p className="auth-intro">{authIntro}</p>

        <button
          type="button"
          className="google-btn"
          disabled={isBusy}
          onClick={() => void handleGoogleSignIn()}
        >
          <GoogleGlyph />
          <span>{busyAction === 'google' ? 'Opening Google...' : 'Continue with Google'}</span>
        </button>

        <div className="auth-divider" aria-hidden="true">
          <span>or</span>
        </div>

        <div className="segmented auth-method-switch" role="group" aria-label="Sign-in method">
          <button
            type="button"
            className="segmented-item auth-method-btn"
            aria-pressed={method === 'email'}
            disabled={isBusy}
            onClick={() => {
              setMethod('email');
              resetMessages();
            }}
          >
            <Mail size={14} aria-hidden="true" />
            <span>Email</span>
          </button>

          <button
            type="button"
            className="segmented-item auth-method-btn"
            aria-pressed={method === 'phone'}
            disabled={isBusy}
            onClick={() => {
              setMethod('phone');
              resetMessages();
            }}
          >
            <Phone size={14} aria-hidden="true" />
            <span>Phone</span>
          </button>
        </div>

        {errorMsg && (
          <div className="auth-alert error" role="alert">
            {errorMsg}
          </div>
        )}

        {infoMsg && (
          <div className="auth-alert info" role="status">
            {infoMsg}
          </div>
        )}

        {method === 'email' && (
          <form className="auth-form" onSubmit={(e) => void handleEmailSubmit(e)}>
            <div className="auth-submode-row">
              <div className="segmented" role="group" aria-label="Email account mode">
                <button
                  type="button"
                  className="segmented-item"
                  aria-pressed={emailMode === 'signin'}
                  disabled={isBusy}
                  onClick={() => {
                    setEmailMode('signin');
                    resetMessages();
                  }}
                >
                  Sign in
                </button>
                <button
                  type="button"
                  className="segmented-item"
                  aria-pressed={emailMode === 'signup'}
                  disabled={isBusy}
                  onClick={() => {
                    setEmailMode('signup');
                    resetMessages();
                  }}
                >
                  Create account
                </button>
              </div>

              {emailMode !== 'reset' ? (
                <button
                  type="button"
                  className="auth-link-btn"
                  disabled={isBusy}
                  onClick={() => {
                    setEmailMode('reset');
                    resetMessages();
                  }}
                >
                  Forgot password?
                </button>
              ) : (
                <button
                  type="button"
                  className="auth-link-btn"
                  disabled={isBusy}
                  onClick={() => {
                    setEmailMode('signin');
                    resetMessages();
                  }}
                >
                  Back to sign in
                </button>
              )}
            </div>

            {emailMode === 'signup' && (
              <div className="field-group">
                <label htmlFor={nameId} className="field-label">
                  Name (optional)
                </label>
                <input
                  id={nameId}
                  type="text"
                  className="text-input"
                  autoComplete="name"
                  placeholder="Your display name"
                  value={displayName}
                  onChange={(e) => setDisplayName(e.target.value)}
                  maxLength={60}
                />
              </div>
            )}

            <div className="field-group">
              <label htmlFor={emailId} className="field-label">
                Email address
              </label>
              <input
                id={emailId}
                type="email"
                className="text-input"
                autoComplete="email"
                placeholder="trader@example.com"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                required
              />
            </div>

            {emailMode !== 'reset' && (
              <div className="field-group">
                <label htmlFor={passwordId} className="field-label">
                  Password
                </label>
                <input
                  id={passwordId}
                  type="password"
                  className="text-input"
                  autoComplete={emailMode === 'signup' ? 'new-password' : 'current-password'}
                  placeholder={emailMode === 'signup' ? 'At least 6 characters' : 'Enter password'}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  minLength={6}
                  required
                />
              </div>
            )}

            <button type="submit" className="btn-primary auth-submit" disabled={isBusy}>
              {busyAction === 'email'
                ? 'Please wait...'
                : emailMode === 'signup'
                  ? 'Create account'
                  : emailMode === 'reset'
                    ? 'Send reset link'
                    : 'Sign in with email'}
            </button>
          </form>
        )}

        {method === 'phone' && phoneStep === 'enter_phone' && (
          <form className="auth-form" onSubmit={(e) => void handleSendPhoneOtp(e)}>
            <div className="field-group">
              <label htmlFor={phoneId} className="field-label">
                Phone number
              </label>
              <input
                id={phoneId}
                type="tel"
                className="text-input mono"
                autoComplete="tel"
                placeholder="+91 98765 43210"
                value={phoneInput}
                onChange={(e) => setPhoneInput(e.target.value)}
                required
              />
              <span className="auth-helper">
                Enter an international number or a 10-digit Indian mobile number (+91).
              </span>
            </div>

            <div className="recaptcha-slot" ref={recaptchaSlotRef} />

            <button type="submit" className="btn-primary auth-submit" disabled={isBusy}>
              {busyAction === 'phone-send' ? 'Sending code...' : 'Send verification code'}
            </button>
          </form>
        )}

        {method === 'phone' && phoneStep === 'enter_otp' && (
          <form className="auth-form" onSubmit={(e) => void handleVerifyOtp(e)}>
            <p className="auth-helper">
              Enter the 6-digit SMS code sent to <strong className="num">{sentPhoneE164}</strong>.
            </p>

            <div className="field-group">
              <label htmlFor={otpId} className="field-label">
                Verification code
              </label>
              <input
                id={otpId}
                type="text"
                inputMode="numeric"
                autoComplete="one-time-code"
                className="text-input mono"
                placeholder="123456"
                maxLength={6}
                value={otpCode}
                onChange={(e) => setOtpCode(e.target.value.replace(/\D/g, '').slice(0, 6))}
                required
              />
            </div>

            <div className="auth-otp-actions">
              <button
                type="button"
                className="btn-subtle"
                disabled={isBusy}
                onClick={() => {
                  confirmationRef.current = null;
                  setOtpCode('');
                  setPhoneStep('enter_phone');
                  resetMessages();
                }}
              >
                Change number
              </button>
              <button type="submit" className="btn-primary" disabled={isBusy}>
                {busyAction === 'phone-verify' ? 'Verifying...' : 'Verify code'}
              </button>
            </div>
          </form>
        )}

        <button
          type="button"
          className="btn-subtle auth-guest-btn"
          disabled={isBusy}
          onClick={() => dialogRef.current?.close()}
        >
          Continue as guest
        </button>

        <p className="auth-guest-note">
          Guest mode saves your watchlist and taste profile on this device.
        </p>
          </>
        )}
      </div>
    </dialog>
  );
}
