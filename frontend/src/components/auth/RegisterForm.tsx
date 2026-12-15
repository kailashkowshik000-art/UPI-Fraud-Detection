import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import {
  AlertCircle,
  AtSign,
  CheckCircle2,
  Loader2,
  Mail,
  UserCheck,
  UserPlus,
} from 'lucide-react';
import { useAuth } from '../../context/AuthContext';
import { extractErrorMessage } from '../../services/api';
import { AuthActionResponse } from '../../types/auth';
import { PasswordInput } from './PasswordInput';
import { PasswordStrengthIndicator, evaluatePasswordRules } from './PasswordStrengthIndicator';

const EMAIL_PATTERN = /^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$/;
const USERNAME_PATTERN = /^[A-Za-z0-9_.-]{3,32}$/;

export const RegisterForm: React.FC = () => {
  const { register } = useAuth();
  const [fullName, setFullName] = useState('');
  const [email, setEmail] = useState('');
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [acceptTerms, setAcceptTerms] = useState(false);

  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({});
  const [result, setResult] = useState<AuthActionResponse | null>(null);

  const validate = () => {
    const errs: Record<string, string> = {};
    if (fullName.trim().length < 2) errs.fullName = 'Full name must be at least 2 characters.';
    if (!EMAIL_PATTERN.test(email.trim())) errs.email = 'Please enter a valid email address.';
    if (!USERNAME_PATTERN.test(username.trim())) {
      errs.username = 'Username must be 3–32 characters (letters, numbers, _, -, .).';
    }
    const unmet = evaluatePasswordRules(password).filter((r) => !r.passed);
    if (unmet.length > 0) {
      errs.password = unmet.map((r) => r.label).join('. ');
    }
    if (password !== confirmPassword) {
      errs.confirmPassword = 'Passwords do not match.';
    }
    if (!acceptTerms) {
      errs.acceptTerms = 'Please accept the terms and conditions to continue.';
    }
    setFieldErrors(errs);
    return Object.keys(errs).length === 0;
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    if (!validate()) return;

    setSubmitting(true);
    try {
      const res = await register({
        full_name: fullName.trim(),
        email: email.trim(),
        username: username.trim(),
        password,
        confirm_password: confirmPassword,
        accept_terms: acceptTerms,
      });
      setResult(res);
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setSubmitting(false);
    }
  };

  if (result) {
    const devPreview = result.development_preview;
    return (
      <div className="space-y-4">
        <div className="rounded-sm border border-[#00BFA5]/40 bg-[#00BFA5]/10 p-4 space-y-2">
          <div className="flex items-center gap-2 text-sm font-semibold text-[#00BFA5]">
            <CheckCircle2 className="w-5 h-5 shrink-0" />
            <span>Account Created</span>
          </div>
          <p className="text-xs text-[#EAF0F5] leading-relaxed">{result.message}</p>
        </div>

        {devPreview && devPreview.verification_token && (
          <div className="rounded-sm border border-[#F0A44B]/40 bg-[#F0A44B]/10 p-4 space-y-2 text-xs">
            <div className="font-mono text-[10px] uppercase tracking-wider text-[#F0A44B] font-semibold">
              Development Verification Helper (SMTP Not Configured)
            </div>
            <p className="text-[#C7D6E4] leading-relaxed">{devPreview.message}</p>
            <Link
              to={`/verify-email?token=${encodeURIComponent(devPreview.verification_token)}`}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-sm bg-[#00BFA5] text-[#071321] font-semibold hover:bg-[#00A892] transition"
            >
              <UserCheck className="w-4 h-4" />
              Verify Email Now
            </Link>
          </div>
        )}

        <div className="flex items-center justify-between pt-2">
          <Link
            to="/verify-email"
            className="text-xs text-[#22B8CF] hover:text-[#00BFA5] transition"
          >
            Go to Email Verification
          </Link>
          <Link
            to="/login"
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-sm bg-[#142B40] border border-[#243C52] hover:border-[#00BFA5] text-xs font-semibold text-[#EAF0F5] transition"
          >
            Proceed to Sign In
          </Link>
        </div>
      </div>
    );
  }

  return (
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

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
        <div className="space-y-1.5">
          <label htmlFor="reg-fullname" className="block text-xs font-medium text-[#EAF0F5]">
            Full name <span className="text-[#EF5350]">*</span>
          </label>
          <input
            id="reg-fullname"
            type="text"
            value={fullName}
            onChange={(e) => setFullName(e.target.value)}
            placeholder="Aarav Sharma"
            autoComplete="name"
            required
            disabled={submitting}
            className="w-full rounded-sm border border-[#243C52] bg-[#0B1B2B] px-3 py-2.5 text-sm text-[#EAF0F5] placeholder-[#8FA3B8]/60 focus:border-[#00BFA5] focus:outline-none focus:ring-1 focus:ring-[#00BFA5]/40 transition"
          />
          {fieldErrors.fullName && <p className="text-[11px] text-[#EF5350]">{fieldErrors.fullName}</p>}
        </div>

        <div className="space-y-1.5">
          <label htmlFor="reg-username" className="block text-xs font-medium text-[#EAF0F5]">
            Username <span className="text-[#EF5350]">*</span>
          </label>
          <div className="relative">
            <AtSign className="w-4 h-4 text-[#8FA3B8] absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
            <input
              id="reg-username"
              type="text"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              placeholder="analyst_01"
              autoComplete="username"
              required
              disabled={submitting}
              className="w-full rounded-sm border border-[#243C52] bg-[#0B1B2B] pl-9 pr-3 py-2.5 text-sm text-[#EAF0F5] placeholder-[#8FA3B8]/60 focus:border-[#00BFA5] focus:outline-none focus:ring-1 focus:ring-[#00BFA5]/40 transition"
            />
          </div>
          {fieldErrors.username && <p className="text-[11px] text-[#EF5350]">{fieldErrors.username}</p>}
        </div>
      </div>

      <div className="space-y-1.5">
        <label htmlFor="reg-email" className="block text-xs font-medium text-[#EAF0F5]">
          Email address <span className="text-[#EF5350]">*</span>
        </label>
        <div className="relative">
          <Mail className="w-4 h-4 text-[#8FA3B8] absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
          <input
            id="reg-email"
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
        {fieldErrors.email && <p className="text-[11px] text-[#EF5350]">{fieldErrors.email}</p>}
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
        <PasswordInput
          id="reg-password"
          label="Password"
          value={password}
          onChange={setPassword}
          placeholder="Create strong password"
          autoComplete="new-password"
          error={fieldErrors.password}
          disabled={submitting}
        />

        <PasswordInput
          id="reg-confirm-password"
          label="Confirm password"
          value={confirmPassword}
          onChange={setConfirmPassword}
          placeholder="Re-enter password"
          autoComplete="new-password"
          error={fieldErrors.confirmPassword}
          disabled={submitting}
        />
      </div>

      <PasswordStrengthIndicator password={password} />

      <div className="space-y-1">
        <label className="inline-flex items-start gap-2.5 text-xs text-[#C7D6E4] cursor-pointer select-none">
          <input
            type="checkbox"
            checked={acceptTerms}
            onChange={(e) => setAcceptTerms(e.target.checked)}
            disabled={submitting}
            className="mt-0.5 h-4 w-4 rounded-xs border border-[#243C52] bg-[#0B1B2B] accent-[#00BFA5]"
          />
          <span>
            I agree to use this fraud intelligence workspace strictly for authorized investigation and academic evaluation purposes.
          </span>
        </label>
        {fieldErrors.acceptTerms && (
          <p className="text-[11px] text-[#EF5350]">{fieldErrors.acceptTerms}</p>
        )}
      </div>

      <button
        type="submit"
        disabled={submitting}
        className="w-full inline-flex items-center justify-center gap-2 rounded-sm bg-[#00BFA5] hover:bg-[#00A892] disabled:opacity-60 text-[#071321] font-semibold text-sm py-2.5 px-4 transition shadow-sm"
      >
        {submitting ? (
          <>
            <Loader2 className="w-4 h-4 animate-spin" />
            Creating Account...
          </>
        ) : (
          <>
            <UserPlus className="w-4 h-4" />
            Create Account
          </>
        )}
      </button>

      <div className="pt-3 border-t border-[#243C52] text-center text-xs text-[#8FA3B8]">
        Already have an account?{' '}
        <Link to="/login" className="text-[#00BFA5] font-semibold hover:underline">
          Sign In
        </Link>
      </div>
    </form>
  );
};
