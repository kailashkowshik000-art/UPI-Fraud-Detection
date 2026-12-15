import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import { AlertCircle, ArrowLeft, CheckCircle2, KeyRound, Loader2, Mail } from 'lucide-react';
import { AuthShell } from '../components/auth/AuthShell';
import { authService } from '../services/authService';
import { extractErrorMessage } from '../services/api';
import { AuthActionResponse } from '../types/auth';

const EMAIL_PATTERN = /^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$/;

export const ForgotPasswordPage: React.FC = () => {
  const [email, setEmail] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AuthActionResponse | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    if (!EMAIL_PATTERN.test(email.trim())) {
      setError('Please enter a valid email address.');
      return;
    }

    setSubmitting(true);
    try {
      const res = await authService.forgotPassword(email.trim());
      setResult(res);
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <AuthShell
      title="Password Recovery"
      subtitle="Enter your registered email address and we will issue a time-limited single-use reset link."
    >
      {result ? (
        <div className="space-y-4">
          <div className="rounded-sm border border-[#00BFA5]/40 bg-[#00BFA5]/10 p-4 space-y-2">
            <div className="flex items-center gap-2 text-sm font-semibold text-[#00BFA5]">
              <CheckCircle2 className="w-5 h-5 shrink-0" />
              <span>Recovery Request Processed</span>
            </div>
            <p className="text-xs text-[#EAF0F5] leading-relaxed">{result.message}</p>
          </div>

          {result.development_preview?.reset_token && (
            <div className="rounded-sm border border-[#F0A44B]/40 bg-[#F0A44B]/10 p-4 space-y-2 text-xs">
              <div className="font-mono text-[10px] uppercase tracking-wider text-[#F0A44B] font-semibold">
                Development Reset Helper (SMTP Not Configured)
              </div>
              <p className="text-[#C7D6E4] leading-relaxed">{result.development_preview.message}</p>
              <Link
                to={`/reset-password?token=${encodeURIComponent(result.development_preview.reset_token)}`}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-sm bg-[#00BFA5] text-[#071321] font-semibold hover:bg-[#00A892] transition"
              >
                <KeyRound className="w-4 h-4" />
                Open Reset Password Page
              </Link>
            </div>
          )}

          <div className="pt-2">
            <Link
              to="/login"
              className="inline-flex items-center gap-1.5 text-xs font-medium text-[#22B8CF] hover:text-[#00BFA5]"
            >
              <ArrowLeft className="w-3.5 h-3.5" />
              Back to Sign In
            </Link>
          </div>
        </div>
      ) : (
        <form onSubmit={handleSubmit} noValidate className="space-y-4">
          {error && (
            <div
              role="alert"
              className="rounded-sm border border-[#EF5350]/40 bg-[#EF5350]/10 px-3.5 py-2.5 text-xs text-[#EAF0F5] flex items-start gap-2.5"
            >
              <AlertCircle className="w-4 h-4 text-[#EF5350] shrink-0 mt-0.5" />
              <span>{error}</span>
            </div>
          )}

          <div className="space-y-1.5">
            <label htmlFor="forgot-email" className="block text-xs font-medium text-[#EAF0F5]">
              Email address <span className="text-[#EF5350]">*</span>
            </label>
            <div className="relative">
              <Mail className="w-4 h-4 text-[#8FA3B8] absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                id="forgot-email"
                type="email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="analyst@organization.com"
                autoComplete="email"
                required
                disabled={submitting}
                className="w-full rounded-sm border border-[#243C52] bg-[#0B1B2B] pl-9 pr-3 py-2.5 text-sm text-[#EAF0F5] placeholder-[#8FA3B8]/60 focus:border-[#00BFA5] focus:outline-none focus:ring-1 focus:ring-[#00BFA5]/40 transition"
              />
            </div>
          </div>

          <button
            type="submit"
            disabled={submitting}
            className="w-full inline-flex items-center justify-center gap-2 rounded-sm bg-[#00BFA5] hover:bg-[#00A892] disabled:opacity-60 text-[#071321] font-semibold text-sm py-2.5 px-4 transition"
          >
            {submitting && <Loader2 className="w-4 h-4 animate-spin" />}
            Send Recovery Instructions
          </button>

          <div className="pt-3 border-t border-[#243C52] space-y-2 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <Link
                to="/login"
                className="inline-flex items-center gap-1 text-[#22B8CF] hover:text-[#00BFA5]"
              >
                <ArrowLeft className="w-3.5 h-3.5" />
                Back to Sign In
              </Link>
              <Link to="/register" className="text-[#8FA3B8] hover:text-[#EAF0F5]">
                Create Account
              </Link>
            </div>
            <div className="flex flex-wrap items-center gap-3 text-[11px] text-[#8FA3B8]">
              <Link to="/recover-username" className="hover:text-[#00BFA5] transition">
                Forgot Username?
              </Link>
              <span>•</span>
              <Link to="/account-recovery" className="hover:text-[#00BFA5] transition">
                Recover Locked / Compromised Account
              </Link>
              <span>•</span>
              <Link to="/verify-email" className="hover:text-[#00BFA5] transition">
                Verify Email
              </Link>
            </div>
          </div>
        </form>
      )}
    </AuthShell>
  );
};
