import React, { useEffect, useState } from 'react';
import { Link, useNavigate, useSearchParams } from 'react-router-dom';
import { AlertCircle, ArrowLeft, CheckCircle2, KeyRound, Loader2 } from 'lucide-react';
import { AuthShell } from '../components/auth/AuthShell';
import { PasswordInput } from '../components/auth/PasswordInput';
import {
  PasswordStrengthIndicator,
  evaluatePasswordRules,
} from '../components/auth/PasswordStrengthIndicator';
import { authService } from '../services/authService';
import { extractErrorMessage } from '../services/api';

export const ResetPasswordPage: React.FC = () => {
  const [searchParams] = useSearchParams();
  const navigate = useNavigate();
  const queryToken = searchParams.get('token') || '';

  const [token, setToken] = useState(queryToken);
  const [newPassword, setNewPassword] = useState('');
  const [confirmNewPassword, setConfirmNewPassword] = useState('');

  const [checkingToken, setCheckingToken] = useState(Boolean(queryToken));
  const [tokenValid, setTokenValid] = useState<boolean>(!queryToken);
  const [tokenStatusMessage, setTokenStatusMessage] = useState<string | null>(null);

  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [successMessage, setSuccessMessage] = useState<string | null>(null);
  const [redirectCountdown, setRedirectCountdown] = useState<number | null>(null);

  useEffect(() => {
    if (!successMessage) return;
    setRedirectCountdown(3);
    const interval = window.setInterval(() => {
      setRedirectCountdown((prev) => (prev !== null && prev > 1 ? prev - 1 : 0));
    }, 1000);
    const timer = window.setTimeout(() => {
      navigate('/login', { replace: true });
    }, 3000);
    return () => {
      window.clearInterval(interval);
      window.clearTimeout(timer);
    };
  }, [successMessage, navigate]);

  useEffect(() => {
    if (!queryToken) {
      setTokenValid(false);
      setTokenStatusMessage('No reset token found in the link. Paste your token below or request a new reset email.');
      return;
    }

    let active = true;
    const validate = async () => {
      setCheckingToken(true);
      try {
        const res = await authService.validateResetToken(queryToken);
        if (!active) return;
        setTokenValid(res.valid);
        setTokenStatusMessage(res.valid ? null : res.message);
      } catch (err) {
        if (!active) return;
        setTokenValid(false);
        setTokenStatusMessage(extractErrorMessage(err));
      } finally {
        if (active) setCheckingToken(false);
      }
    };
    validate();
    return () => {
      active = false;
    };
  }, [queryToken]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);

    if (!token.trim()) {
      setError('A valid password reset token is required.');
      return;
    }
    const unmet = evaluatePasswordRules(newPassword).filter((r) => !r.passed);
    if (unmet.length > 0) {
      setError(unmet.map((r) => r.label).join('. '));
      return;
    }
    if (newPassword !== confirmNewPassword) {
      setError('New password and confirmation do not match.');
      return;
    }

    setSubmitting(true);
    try {
      const res = await authService.resetPassword({
        token: token.trim(),
        new_password: newPassword,
        confirm_new_password: confirmNewPassword,
      });
      setSuccessMessage(res.message);
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <AuthShell
      title="Set New Password"
      subtitle="Choose a strong new password for your UPI Fraud Intelligence account."
    >
      {checkingToken ? (
        <div className="py-10 flex items-center justify-center gap-2 text-xs text-[#8FA3B8]">
          <Loader2 className="w-4 h-4 animate-spin text-[#00BFA5]" />
          <span>Validating recovery token...</span>
        </div>
      ) : successMessage ? (
        <div className="space-y-4">
          <div className="rounded-sm border border-[#00BFA5]/40 bg-[#00BFA5]/10 p-4 space-y-2">
            <div className="flex items-center gap-2 text-sm font-semibold text-[#00BFA5]">
              <CheckCircle2 className="w-5 h-5 shrink-0" />
              <span>Password Reset Complete</span>
            </div>
            <p className="text-xs text-[#EAF0F5] leading-relaxed">{successMessage}</p>
            {redirectCountdown !== null && (
              <p className="text-[11px] font-mono text-[#22B8CF]">
                Redirecting to Sign In in {redirectCountdown}s...
              </p>
            )}
          </div>
          <Link
            to="/login"
            className="inline-flex items-center justify-center gap-2 rounded-sm bg-[#00BFA5] hover:bg-[#00A892] text-[#071321] font-semibold text-xs py-2.5 px-4 transition"
          >
            Sign In with New Password
          </Link>
        </div>
      ) : (
        <form onSubmit={handleSubmit} noValidate className="space-y-4">
          {tokenStatusMessage && !tokenValid && (
            <div className="rounded-sm border border-[#F0A44B]/40 bg-[#F0A44B]/10 px-3.5 py-2.5 text-xs text-[#EAF0F5] flex items-start gap-2.5">
              <AlertCircle className="w-4 h-4 text-[#F0A44B] shrink-0 mt-0.5" />
              <span>{tokenStatusMessage}</span>
            </div>
          )}

          {error && (
            <div
              role="alert"
              className="rounded-sm border border-[#EF5350]/40 bg-[#EF5350]/10 px-3.5 py-2.5 text-xs text-[#EAF0F5] flex items-start gap-2.5"
            >
              <AlertCircle className="w-4 h-4 text-[#EF5350] shrink-0 mt-0.5" />
              <span>{error}</span>
            </div>
          )}

          {!queryToken && (
            <div className="space-y-1.5">
              <label htmlFor="reset-token" className="block text-xs font-medium text-[#EAF0F5]">
                Recovery token <span className="text-[#EF5350]">*</span>
              </label>
              <input
                id="reset-token"
                type="text"
                value={token}
                onChange={(e) => setToken(e.target.value)}
                placeholder="Paste your password reset token"
                required
                disabled={submitting}
                className="w-full rounded-sm border border-[#243C52] bg-[#0B1B2B] px-3 py-2 text-xs font-mono text-[#EAF0F5] focus:border-[#00BFA5] focus:outline-none"
              />
            </div>
          )}

          <PasswordInput
            id="reset-new-pw"
            label="New password"
            value={newPassword}
            onChange={setNewPassword}
            placeholder="Create strong new password"
            autoComplete="new-password"
            disabled={submitting || (Boolean(queryToken) && !tokenValid)}
          />

          <PasswordInput
            id="reset-confirm-pw"
            label="Confirm new password"
            value={confirmNewPassword}
            onChange={setConfirmNewPassword}
            placeholder="Re-enter new password"
            autoComplete="new-password"
            disabled={submitting || (Boolean(queryToken) && !tokenValid)}
          />

          <PasswordStrengthIndicator password={newPassword} />

          <button
            type="submit"
            disabled={submitting || (Boolean(queryToken) && !tokenValid)}
            className="w-full inline-flex items-center justify-center gap-2 rounded-sm bg-[#00BFA5] hover:bg-[#00A892] disabled:opacity-60 text-[#071321] font-semibold text-sm py-2.5 px-4 transition"
          >
            {submitting ? <Loader2 className="w-4 h-4 animate-spin" /> : <KeyRound className="w-4 h-4" />}
            Reset Password
          </button>

          <div className="pt-3 border-t border-[#243C52] flex items-center justify-between text-xs">
            <Link to="/forgot-password" className="text-[#22B8CF] hover:text-[#00BFA5]">
              Request a New Reset Link
            </Link>
            <Link to="/login" className="inline-flex items-center gap-1 text-[#8FA3B8] hover:text-[#EAF0F5]">
              <ArrowLeft className="w-3.5 h-3.5" />
              Back to Sign In
            </Link>
          </div>
        </form>
      )}
    </AuthShell>
  );
};
