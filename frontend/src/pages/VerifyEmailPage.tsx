import React, { useEffect, useRef, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import {
  AlertCircle,
  ArrowLeft,
  CheckCircle2,
  Loader2,
  MailCheck,
  Send,
} from 'lucide-react';
import { AuthShell } from '../components/auth/AuthShell';
import { authService } from '../services/authService';
import { extractErrorMessage } from '../services/api';
import { AuthActionResponse } from '../types/auth';
import { useAuth } from '../context/AuthContext';

export const VerifyEmailPage: React.FC = () => {
  const [searchParams] = useSearchParams();
  const queryToken = searchParams.get('token') || '';
  const { refreshUser, isAuthenticated } = useAuth();

  const [manualToken, setManualToken] = useState(queryToken);
  const [resendEmail, setResendEmail] = useState('');
  const [verifying, setVerifying] = useState(Boolean(queryToken));
  const [resending, setResending] = useState(false);

  const [verifiedMsg, setVerifiedMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [resendResult, setResendResult] = useState<AuthActionResponse | null>(null);
  const autoVerifiedTokenRef = useRef<string | null>(null);

  const runVerification = async (tok: string) => {
    if (!tok.trim()) {
      setError('Please enter a verification token.');
      return;
    }
    setVerifying(true);
    setError(null);
    try {
      const res = await authService.verifyEmail(tok.trim());
      setVerifiedMsg(res.message);
      if (isAuthenticated) {
        await refreshUser();
      }
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setVerifying(false);
    }
  };

  useEffect(() => {
    if (queryToken && autoVerifiedTokenRef.current !== queryToken) {
      autoVerifiedTokenRef.current = queryToken;
      runVerification(queryToken);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [queryToken]);

  const handleResend = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setResendResult(null);
    setResending(true);
    try {
      const res = await authService.resendVerification(resendEmail.trim() || undefined);
      setResendResult(res);
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setResending(false);
    }
  };

  return (
    <AuthShell
      title="Email Verification"
      subtitle="Confirm ownership of your email address using your time-limited verification link or token."
    >
      <div className="space-y-5">
        {verifying ? (
          <div className="py-8 flex items-center justify-center gap-2 text-xs text-[#8FA3B8]">
            <Loader2 className="w-4 h-4 animate-spin text-[#00BFA5]" />
            <span>Verifying your email token...</span>
          </div>
        ) : verifiedMsg ? (
          <div className="space-y-4">
            <div className="rounded-sm border border-[#00BFA5]/40 bg-[#00BFA5]/10 p-4 space-y-2">
              <div className="flex items-center gap-2 text-sm font-semibold text-[#00BFA5]">
                <CheckCircle2 className="w-5 h-5 shrink-0" />
                <span>Email Verified</span>
              </div>
              <p className="text-xs text-[#EAF0F5] leading-relaxed">{verifiedMsg}</p>
            </div>
            <Link
              to={isAuthenticated ? '/dashboard' : '/login'}
              className="inline-flex items-center justify-center gap-2 rounded-sm bg-[#00BFA5] hover:bg-[#00A892] text-[#071321] font-semibold text-xs py-2.5 px-4 transition"
            >
              {isAuthenticated ? 'Continue to Dashboard' : 'Proceed to Sign In'}
            </Link>
          </div>
        ) : (
          <>
            {error && (
              <div
                role="alert"
                className="rounded-sm border border-[#EF5350]/40 bg-[#EF5350]/10 px-3.5 py-2.5 text-xs text-[#EAF0F5] flex items-start gap-2.5"
              >
                <AlertCircle className="w-4 h-4 text-[#EF5350] shrink-0 mt-0.5" />
                <span>{error}</span>
              </div>
            )}

            <form
              onSubmit={(e) => {
                e.preventDefault();
                runVerification(manualToken);
              }}
              className="space-y-3"
            >
              <label htmlFor="verify-token" className="block text-xs font-medium text-[#EAF0F5]">
                Verification token
              </label>
              <div className="flex gap-2">
                <input
                  id="verify-token"
                  type="text"
                  value={manualToken}
                  onChange={(e) => setManualToken(e.target.value)}
                  placeholder="Paste verification token"
                  className="flex-1 rounded-sm border border-[#243C52] bg-[#0B1B2B] px-3 py-2 text-xs font-mono text-[#EAF0F5] focus:border-[#00BFA5] focus:outline-none"
                />
                <button
                  type="submit"
                  className="inline-flex items-center gap-1.5 px-4 py-2 rounded-sm bg-[#00BFA5] hover:bg-[#00A892] text-[#071321] text-xs font-semibold transition"
                >
                  <MailCheck className="w-4 h-4" />
                  Verify
                </button>
              </div>
            </form>

            <div className="pt-4 border-t border-[#243C52] space-y-3">
              <h2 className="text-xs font-semibold text-[#EAF0F5]">Need a new verification link?</h2>
              <form onSubmit={handleResend} className="flex flex-col sm:flex-row gap-2">
                <input
                  type="email"
                  value={resendEmail}
                  onChange={(e) => setResendEmail(e.target.value)}
                  placeholder="Enter your registered email"
                  aria-label="Email address for resending verification"
                  className="flex-1 rounded-sm border border-[#243C52] bg-[#0B1B2B] px-3 py-2 text-xs text-[#EAF0F5] focus:border-[#00BFA5] focus:outline-none"
                />
                <button
                  type="submit"
                  disabled={resending}
                  className="inline-flex items-center justify-center gap-1.5 px-4 py-2 rounded-sm border border-[#243C52] bg-[#142B40] hover:border-[#00BFA5] text-xs font-medium text-[#EAF0F5] transition"
                >
                  {resending ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Send className="w-3.5 h-3.5" />}
                  Resend Link
                </button>
              </form>

              {resendResult && (
                <div className="rounded-sm border border-[#00BFA5]/30 bg-[#00BFA5]/10 p-3 space-y-2 text-xs">
                  <p className="text-[#EAF0F5]">{resendResult.message}</p>
                  {resendResult.development_preview?.verification_token && (
                    <button
                      type="button"
                      onClick={() => runVerification(resendResult.development_preview!.verification_token!)}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-sm bg-[#00BFA5] text-[#071321] font-semibold hover:bg-[#00A892] transition"
                    >
                      Verify Now (Development Mode Only)
                    </button>
                  )}
                </div>
              )}
            </div>
          </>
        )}

        <div className="pt-3 border-t border-[#243C52] flex flex-wrap items-center justify-between gap-2">
          <Link
            to="/login"
            className="inline-flex items-center gap-1 text-xs text-[#22B8CF] hover:text-[#00BFA5]"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            Back to Sign In
          </Link>
          <div className="flex items-center gap-3 text-[11px] text-[#8FA3B8]">
            <Link to="/forgot-password" className="hover:text-[#00BFA5]">
              Forgot Password?
            </Link>
            <span>•</span>
            <Link to="/account-recovery" className="hover:text-[#00BFA5]">
              Account Recovery
            </Link>
          </div>
        </div>
      </div>
    </AuthShell>
  );
};
