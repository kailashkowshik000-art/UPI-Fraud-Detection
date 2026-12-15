import React, { useEffect, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import {
  AlertCircle,
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  KeyRound,
  Loader2,
  Lock,
  MailWarning,
  ShieldAlert,
  UserCheck,
  UserX,
} from 'lucide-react';
import { AuthShell } from '../components/auth/AuthShell';
import { authService } from '../services/authService';
import { extractErrorMessage } from '../services/api';
import { AuthActionResponse } from '../types/auth';

type RecoveryMode = 'locked' | 'suspicious' | 'lost-email' | 'disabled' | 'unverified';

const MODES: Array<{ id: RecoveryMode; label: string }> = [
  { id: 'locked', label: 'Locked Account' },
  { id: 'suspicious', label: 'Suspicious Access' },
  { id: 'lost-email', label: 'Lost Email Access' },
  { id: 'disabled', label: 'Disabled Account' },
  { id: 'unverified', label: 'Unverified Email' },
];

export const AccountRecoveryPage: React.FC = () => {
  const [searchParams, setSearchParams] = useSearchParams();
  const initialMode = (searchParams.get('mode') as RecoveryMode) || 'locked';
  const queryToken = searchParams.get('token') || '';

  const [mode, setMode] = useState<RecoveryMode>(
    MODES.some((m) => m.id === initialMode) ? initialMode : 'locked'
  );

  // Common inputs
  const [email, setEmail] = useState('');
  const [username, setUsername] = useState('');
  const [contactEmail, setContactEmail] = useState('');
  const [explanation, setExplanation] = useState('');
  const [token, setToken] = useState(queryToken);
  const [requireResetOnSuspicious, setRequireResetOnSuspicious] = useState(true);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AuthActionResponse | null>(null);

  useEffect(() => {
    const m = searchParams.get('mode') as RecoveryMode | null;
    if (m && MODES.some((item) => item.id === m)) {
      setMode(m);
    }
    const t = searchParams.get('token');
    if (t) setToken(t);
  }, [searchParams]);

  const switchMode = (next: RecoveryMode) => {
    setMode(next);
    setError(null);
    setResult(null);
    setSearchParams({ mode: next });
  };

  const handleLockedRequest = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setResult(null);
    setLoading(true);
    try {
      const res = await authService.requestLockedRecovery(email.trim());
      setResult(res);
      if (res.development_preview?.recovery_token) {
        setToken(res.development_preview.recovery_token);
      }
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setLoading(false);
    }
  };

  const handleLockedConfirm = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setLoading(true);
    try {
      const res = await authService.confirmLockedRecovery(token.trim());
      setResult(res);
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setLoading(false);
    }
  };

  const handleSuspiciousRequest = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setResult(null);
    setLoading(true);
    try {
      const res = await authService.requestSuspiciousRecovery(email.trim());
      setResult(res);
      if (res.development_preview?.recovery_token) {
        setToken(res.development_preview.recovery_token);
      }
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setLoading(false);
    }
  };

  const handleSuspiciousConfirm = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setLoading(true);
    try {
      const res = await authService.confirmSuspiciousRecovery(
        token.trim(),
        requireResetOnSuspicious
      );
      setResult(res);
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setLoading(false);
    }
  };

  const handleLostEmailSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setResult(null);
    setLoading(true);
    try {
      const res = await authService.submitLostEmailRequest(
        username.trim(),
        contactEmail.trim() || undefined,
        explanation.trim()
      );
      setResult(res);
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setLoading(false);
    }
  };

  const handleReactivationSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setResult(null);
    setLoading(true);
    try {
      const res = await authService.submitReactivationRequest(
        username.trim(),
        contactEmail.trim() || undefined,
        explanation.trim()
      );
      setResult(res);
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setLoading(false);
    }
  };

  const handleResendVerification = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setResult(null);
    setLoading(true);
    try {
      const res = await authService.resendVerification(email.trim());
      setResult(res);
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setLoading(false);
    }
  };

  return (
    <AuthShell
      title="Account Security & Recovery Center"
      subtitle="Resolve locked accounts, lost email access, disabled status, verification issues, or suspected unauthorized activity."
    >
      <div className="space-y-5">
        {/* Recovery Scenario Tabs */}
        <div className="flex flex-wrap gap-1.5 pb-3 border-b border-[#243C52]">
          {MODES.map((m) => (
            <button
              key={m.id}
              type="button"
              onClick={() => switchMode(m.id)}
              className={`px-3 py-1.5 rounded-sm text-xs font-medium border transition ${
                mode === m.id
                  ? 'bg-[#00BFA5] text-[#071321] border-[#00BFA5] font-semibold'
                  : 'bg-[#0B1B2B] text-[#8FA3B8] border-[#243C52] hover:text-[#EAF0F5]'
              }`}
            >
              {m.label}
            </button>
          ))}
        </div>

        {error && (
          <div
            role="alert"
            className="rounded-sm border border-[#EF5350]/40 bg-[#EF5350]/10 px-3.5 py-2.5 text-xs text-[#EAF0F5] flex items-start gap-2.5"
          >
            <AlertCircle className="w-4 h-4 text-[#EF5350] shrink-0 mt-0.5" />
            <span>{error}</span>
          </div>
        )}

        {result && (
          <div className="rounded-sm border border-[#00BFA5]/40 bg-[#00BFA5]/10 p-3.5 space-y-2 text-xs">
            <div className="flex items-center gap-2 font-semibold text-[#00BFA5]">
              <CheckCircle2 className="w-4 h-4 shrink-0" />
              <span>Update</span>
            </div>
            <p className="text-[#EAF0F5] leading-relaxed">{result.message}</p>

            {result.development_preview?.recovery_token && (
              <div className="rounded-sm border border-[#F0A44B]/40 bg-[#F0A44B]/10 p-2.5 space-y-1">
                <div className="font-mono text-[10px] uppercase text-[#F0A44B] font-semibold">
                  Development Ownership Token (SMTP Not Configured)
                </div>
                <p className="font-mono text-[11px] break-all text-[#EAF0F5]">
                  {result.development_preview.recovery_token}
                </p>
              </div>
            )}

            {result.development_preview?.reset_token && (
              <div className="pt-1">
                <Link
                  to={`/reset-password?token=${encodeURIComponent(result.development_preview.reset_token)}`}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-sm bg-[#00BFA5] text-[#071321] font-semibold hover:bg-[#00A892]"
                >
                  <KeyRound className="w-3.5 h-3.5" />
                  Set New Password Now (Dev Mode)
                </Link>
              </div>
            )}

            {result.development_preview?.verification_token && (
              <div className="pt-1">
                <Link
                  to={`/verify-email?token=${encodeURIComponent(result.development_preview.verification_token)}`}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-sm bg-[#00BFA5] text-[#071321] font-semibold hover:bg-[#00A892]"
                >
                  <UserCheck className="w-3.5 h-3.5" />
                  Verify Email Now (Dev Mode)
                </Link>
              </div>
            )}
          </div>
        )}

        {/* Mode 1: Locked Account Recovery */}
        {mode === 'locked' && (
          <div className="space-y-4">
            <div className="rounded-sm border border-[#243C52] bg-[#0B1B2B] p-3.5 text-xs text-[#C7D6E4] flex items-start gap-2.5">
              <Lock className="w-4 h-4 text-[#F0A44B] shrink-0 mt-0.5" />
              <div>
                <strong className="text-[#EAF0F5] block mb-0.5">Why accounts lock temporarily</strong>
                Accounts lock automatically for 15 minutes after 5 consecutive incorrect password attempts to prevent unauthorized guessing. You must verify email ownership before unlocking early.
              </div>
            </div>

            <form onSubmit={handleLockedRequest} className="space-y-3">
              <label htmlFor="locked-email" className="block text-xs font-medium text-[#EAF0F5]">
                1. Request unlock verification token via email
              </label>
              <div className="flex flex-col sm:flex-row gap-2">
                <input
                  id="locked-email"
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="Registered email address"
                  className="flex-1 rounded-sm border border-[#243C52] bg-[#0B1B2B] px-3 py-2 text-xs text-[#EAF0F5] focus:border-[#00BFA5] focus:outline-none"
                />
                <button
                  type="submit"
                  disabled={loading}
                  className="px-4 py-2 rounded-sm bg-[#00BFA5] hover:bg-[#00A892] disabled:opacity-60 text-[#071321] text-xs font-semibold transition"
                >
                  {loading ? 'Sending...' : 'Send Unlock Link'}
                </button>
              </div>
            </form>

            <form onSubmit={handleLockedConfirm} className="space-y-3 pt-3 border-t border-[#243C52]">
              <label htmlFor="locked-token" className="block text-xs font-medium text-[#EAF0F5]">
                2. Confirm ownership token to unlock account
              </label>
              <div className="flex flex-col sm:flex-row gap-2">
                <input
                  id="locked-token"
                  type="text"
                  required
                  value={token}
                  onChange={(e) => setToken(e.target.value)}
                  placeholder="Paste ownership verification token"
                  className="flex-1 rounded-sm border border-[#243C52] bg-[#0B1B2B] px-3 py-2 text-xs font-mono text-[#EAF0F5] focus:border-[#00BFA5] focus:outline-none"
                />
                <button
                  type="submit"
                  disabled={loading}
                  className="px-4 py-2 rounded-sm border border-[#00BFA5]/50 bg-[#142B40] hover:bg-[#00BFA5]/20 text-xs font-semibold text-[#00BFA5] transition"
                >
                  Verify &amp; Unlock
                </button>
              </div>
            </form>
          </div>
        )}

        {/* Mode 2: Suspicious Account Access */}
        {mode === 'suspicious' && (
          <div className="space-y-4">
            <div className="rounded-sm border border-[#EF5350]/30 bg-[#EF5350]/10 p-3.5 text-xs text-[#C7D6E4] flex items-start gap-2.5">
              <ShieldAlert className="w-4 h-4 text-[#EF5350] shrink-0 mt-0.5" />
              <div>
                <strong className="text-[#EAF0F5] block mb-0.5">Suspected unauthorized access</strong>
                Confirm email ownership to sign out all active sessions immediately and lock sign-in until you complete a password reset.
              </div>
            </div>

            <form onSubmit={handleSuspiciousRequest} className="space-y-3">
              <label htmlFor="susp-email" className="block text-xs font-medium text-[#EAF0F5]">
                1. Send emergency verification link to your registered email
              </label>
              <div className="flex flex-col sm:flex-row gap-2">
                <input
                  id="susp-email"
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="Registered email address"
                  className="flex-1 rounded-sm border border-[#243C52] bg-[#0B1B2B] px-3 py-2 text-xs text-[#EAF0F5] focus:border-[#00BFA5] focus:outline-none"
                />
                <button
                  type="submit"
                  disabled={loading}
                  className="px-4 py-2 rounded-sm bg-[#EF5350] hover:bg-[#d94340] disabled:opacity-60 text-white text-xs font-semibold transition"
                >
                  Request Lockdown Token
                </button>
              </div>
            </form>

            <form onSubmit={handleSuspiciousConfirm} className="space-y-3 pt-3 border-t border-[#243C52]">
              <label htmlFor="susp-token" className="block text-xs font-medium text-[#EAF0F5]">
                2. Confirm token &amp; revoke all active sessions
              </label>
              <input
                id="susp-token"
                type="text"
                required
                value={token}
                onChange={(e) => setToken(e.target.value)}
                placeholder="Paste security verification token"
                className="w-full rounded-sm border border-[#243C52] bg-[#0B1B2B] px-3 py-2 text-xs font-mono text-[#EAF0F5] focus:border-[#00BFA5] focus:outline-none"
              />
              <label className="inline-flex items-center gap-2 text-xs text-[#C7D6E4] cursor-pointer">
                <input
                  type="checkbox"
                  checked={requireResetOnSuspicious}
                  onChange={(e) => setRequireResetOnSuspicious(e.target.checked)}
                  className="h-4 w-4 accent-[#00BFA5]"
                />
                <span>Require a password reset before restoring sign-in access (Recommended)</span>
              </label>
              <div>
                <button
                  type="submit"
                  disabled={loading}
                  className="inline-flex items-center gap-2 px-4 py-2 rounded-sm border border-[#EF5350]/50 bg-[#142B40] hover:bg-[#EF5350]/20 text-xs font-semibold text-[#EF5350] transition"
                >
                  {loading && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                  Revoke All Active Sessions
                </button>
              </div>
            </form>
          </div>
        )}

        {/* Mode 3: Lost Email Access */}
        {mode === 'lost-email' && (
          <form onSubmit={handleLostEmailSubmit} className="space-y-3.5">
            <div className="rounded-sm border border-[#243C52] bg-[#0B1B2B] p-3.5 text-xs text-[#C7D6E4] flex items-start gap-2.5">
              <MailWarning className="w-4 h-4 text-[#22B8CF] shrink-0 mt-0.5" />
              <div>
                <strong className="text-[#EAF0F5] block mb-0.5">Manual administrator review required</strong>
                For your protection, registered email addresses are never changed automatically. Submit your username and details so an administrator can verify your identity out-of-band.
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div className="space-y-1">
                <label htmlFor="lost-username" className="block text-xs font-medium text-[#EAF0F5]">
                  Username <span className="text-[#EF5350]">*</span>
                </label>
                <input
                  id="lost-username"
                  type="text"
                  required
                  value={username}
                  onChange={(e) => setUsername(e.target.value)}
                  placeholder="your_username"
                  className="w-full rounded-sm border border-[#243C52] bg-[#0B1B2B] px-3 py-2 text-xs text-[#EAF0F5] focus:border-[#00BFA5] focus:outline-none"
                />
              </div>
              <div className="space-y-1">
                <label htmlFor="lost-contact" className="block text-xs font-medium text-[#EAF0F5]">
                  Alternative contact email (optional)
                </label>
                <input
                  id="lost-contact"
                  type="email"
                  value={contactEmail}
                  onChange={(e) => setContactEmail(e.target.value)}
                  placeholder="new-contact@example.com"
                  className="w-full rounded-sm border border-[#243C52] bg-[#0B1B2B] px-3 py-2 text-xs text-[#EAF0F5] focus:border-[#00BFA5] focus:outline-none"
                />
              </div>
            </div>

            <div className="space-y-1">
              <label htmlFor="lost-reason" className="block text-xs font-medium text-[#EAF0F5]">
                Describe your email access issue <span className="text-[#EF5350]">*</span>
              </label>
              <textarea
                id="lost-reason"
                rows={3}
                required
                value={explanation}
                onChange={(e) => setExplanation(e.target.value)}
                placeholder="Explain why you can no longer access your registered email and provide context for manual review..."
                className="w-full rounded-sm border border-[#243C52] bg-[#0B1B2B] px-3 py-2 text-xs text-[#EAF0F5] focus:border-[#00BFA5] focus:outline-none"
              />
            </div>

            <button
              type="submit"
              disabled={loading}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-sm bg-[#00BFA5] hover:bg-[#00A892] disabled:opacity-60 text-[#071321] text-xs font-semibold transition"
            >
              {loading && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
              Submit Recovery Request
            </button>
          </form>
        )}

        {/* Mode 4: Disabled Account Reactivation */}
        {mode === 'disabled' && (
          <form onSubmit={handleReactivationSubmit} className="space-y-3.5">
            <div className="rounded-sm border border-[#F0A44B]/30 bg-[#F0A44B]/10 p-3.5 text-xs text-[#C7D6E4] flex items-start gap-2.5">
              <UserX className="w-4 h-4 text-[#F0A44B] shrink-0 mt-0.5" />
              <div>
                <strong className="text-[#EAF0F5] block mb-0.5">Disabled account reactivation</strong>
                If your account has been disabled, sign-in remains blocked until an authorized administrator reviews and approves your reactivation request.
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div className="space-y-1">
                <label htmlFor="react-id" className="block text-xs font-medium text-[#EAF0F5]">
                  Username or email <span className="text-[#EF5350]">*</span>
                </label>
                <input
                  id="react-id"
                  type="text"
                  required
                  value={username}
                  onChange={(e) => setUsername(e.target.value)}
                  placeholder="username or email"
                  className="w-full rounded-sm border border-[#243C52] bg-[#0B1B2B] px-3 py-2 text-xs text-[#EAF0F5] focus:border-[#00BFA5] focus:outline-none"
                />
              </div>
              <div className="space-y-1">
                <label htmlFor="react-contact" className="block text-xs font-medium text-[#EAF0F5]">
                  Contact email (optional)
                </label>
                <input
                  id="react-contact"
                  type="email"
                  value={contactEmail}
                  onChange={(e) => setContactEmail(e.target.value)}
                  placeholder="contact@example.com"
                  className="w-full rounded-sm border border-[#243C52] bg-[#0B1B2B] px-3 py-2 text-xs text-[#EAF0F5] focus:border-[#00BFA5] focus:outline-none"
                />
              </div>
            </div>

            <div className="space-y-1">
              <label htmlFor="react-reason" className="block text-xs font-medium text-[#EAF0F5]">
                Reactivation justification <span className="text-[#EF5350]">*</span>
              </label>
              <textarea
                id="react-reason"
                rows={3}
                required
                value={explanation}
                onChange={(e) => setExplanation(e.target.value)}
                placeholder="Explain why the account should be reactivated..."
                className="w-full rounded-sm border border-[#243C52] bg-[#0B1B2B] px-3 py-2 text-xs text-[#EAF0F5] focus:border-[#00BFA5] focus:outline-none"
              />
            </div>

            <button
              type="submit"
              disabled={loading}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-sm bg-[#00BFA5] hover:bg-[#00A892] disabled:opacity-60 text-[#071321] text-xs font-semibold transition"
            >
              {loading && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
              Request Reactivation
            </button>
          </form>
        )}

        {/* Mode 5: Unverified Email */}
        {mode === 'unverified' && (
          <div className="space-y-4">
            <div className="rounded-sm border border-[#243C52] bg-[#0B1B2B] p-3.5 text-xs text-[#C7D6E4] flex items-start gap-2.5">
              <AlertTriangle className="w-4 h-4 text-[#22B8CF] shrink-0 mt-0.5" />
              <div>
                <strong className="text-[#EAF0F5] block mb-0.5">Unverified account recovery</strong>
                Request a fresh single-use verification email. Any older unused verification links will be invalidated automatically.
              </div>
            </div>

            <form onSubmit={handleResendVerification} className="space-y-3">
              <label htmlFor="unver-email" className="block text-xs font-medium text-[#EAF0F5]">
                Registered email address
              </label>
              <div className="flex flex-col sm:flex-row gap-2">
                <input
                  id="unver-email"
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="Registered email address"
                  className="flex-1 rounded-sm border border-[#243C52] bg-[#0B1B2B] px-3 py-2 text-xs text-[#EAF0F5] focus:border-[#00BFA5] focus:outline-none"
                />
                <button
                  type="submit"
                  disabled={loading}
                  className="px-4 py-2 rounded-sm bg-[#00BFA5] hover:bg-[#00A892] disabled:opacity-60 text-[#071321] text-xs font-semibold transition"
                >
                  Resend Verification
                </button>
              </div>
            </form>

            <div className="text-xs">
              <Link to="/verify-email" className="text-[#22B8CF] hover:text-[#00BFA5]">
                Already have a verification token? Open Email Verification page →
              </Link>
            </div>
          </div>
        )}

        {/* Shared Footer Navigation */}
        <div className="pt-3 border-t border-[#243C52] flex flex-wrap items-center justify-between gap-2 text-xs">
          <Link to="/login" className="inline-flex items-center gap-1 text-[#22B8CF] hover:text-[#00BFA5]">
            <ArrowLeft className="w-3.5 h-3.5" />
            Back to Sign In
          </Link>
          <div className="flex items-center gap-3 text-[11px] text-[#8FA3B8]">
            <Link to="/forgot-password" className="hover:text-[#00BFA5]">
              Forgot Password?
            </Link>
            <span>•</span>
            <Link to="/recover-username" className="hover:text-[#00BFA5]">
              Forgot Username?
            </Link>
          </div>
        </div>
      </div>
    </AuthShell>
  );
};
