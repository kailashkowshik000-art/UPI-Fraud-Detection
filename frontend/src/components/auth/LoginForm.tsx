import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import { AlertCircle, ArrowRight, Loader2, User } from 'lucide-react';
import { useAuth } from '../../context/AuthContext';
import { extractErrorMessage } from '../../services/api';
import { PasswordInput } from './PasswordInput';

interface LoginFormProps {
  onSuccess: () => void;
}

export const LoginForm: React.FC<LoginFormProps> = ({ onSuccess }) => {
  const { login } = useAuth();
  const [identifier, setIdentifier] = useState('');
  const [password, setPassword] = useState('');
  const [rememberMe, setRememberMe] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [fieldErrors, setFieldErrors] = useState<{ identifier?: string; password?: string }>({});

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    const nextErrors: { identifier?: string; password?: string } = {};

    if (!identifier.trim()) {
      nextErrors.identifier = 'Please enter your email address or username.';
    }
    if (!password) {
      nextErrors.password = 'Please enter your password.';
    }
    setFieldErrors(nextErrors);
    if (Object.keys(nextErrors).length > 0) return;

    setSubmitting(true);
    try {
      await login({
        identifier: identifier.trim(),
        password,
        remember_me: rememberMe,
      });
      onSuccess();
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setSubmitting(false);
    }
  };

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

      <div className="space-y-1.5">
        <label htmlFor="login-identifier" className="block text-xs font-medium text-[#EAF0F5]">
          Email address or username <span className="text-[#EF5350]">*</span>
        </label>
        <div className="relative">
          <User className="w-4 h-4 text-[#8FA3B8] absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
          <input
            id="login-identifier"
            type="text"
            value={identifier}
            onChange={(e) => setIdentifier(e.target.value)}
            placeholder="analyst@example.com or username"
            autoComplete="username"
            required
            disabled={submitting}
            aria-invalid={Boolean(fieldErrors.identifier)}
            className={`w-full rounded-sm border bg-[#0B1B2B] pl-9 pr-3 py-2.5 text-sm text-[#EAF0F5] placeholder-[#8FA3B8]/60 focus:outline-none focus:ring-1 transition ${
              fieldErrors.identifier
                ? 'border-[#EF5350] focus:border-[#EF5350] focus:ring-[#EF5350]/40'
                : 'border-[#243C52] focus:border-[#00BFA5] focus:ring-[#00BFA5]/40'
            }`}
          />
        </div>
        {fieldErrors.identifier && (
          <p className="text-[11px] text-[#EF5350]">{fieldErrors.identifier}</p>
        )}
      </div>

      <PasswordInput
        id="login-password"
        label="Password"
        value={password}
        onChange={setPassword}
        placeholder="Enter your password"
        autoComplete="current-password"
        error={fieldErrors.password}
        disabled={submitting}
      />

      <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
        <label className="inline-flex items-center gap-2 text-xs text-[#C7D6E4] cursor-pointer select-none">
          <input
            type="checkbox"
            checked={rememberMe}
            onChange={(e) => setRememberMe(e.target.checked)}
            disabled={submitting}
            className="h-4 w-4 rounded-xs border border-[#243C52] bg-[#0B1B2B] accent-[#00BFA5] focus:ring-[#00BFA5]"
          />
          <span>Remember me on this device</span>
        </label>

        <div className="flex flex-wrap items-center gap-3 text-xs">
          <Link
            to="/forgot-password"
            className="font-medium text-[#22B8CF] hover:text-[#00BFA5] transition"
          >
            Forgot Password?
          </Link>
          <span className="text-[#243C52]">|</span>
          <Link
            to="/recover-username"
            className="font-medium text-[#22B8CF] hover:text-[#00BFA5] transition"
          >
            Forgot Username?
          </Link>
          <span className="text-[#243C52]">|</span>
          <Link
            to="/account-recovery"
            className="font-medium text-[#22B8CF] hover:text-[#00BFA5] transition"
          >
            Recover Account
          </Link>
        </div>
      </div>

      <button
        type="submit"
        disabled={submitting}
        className="w-full inline-flex items-center justify-center gap-2 rounded-sm bg-[#00BFA5] hover:bg-[#00A892] disabled:opacity-60 text-[#071321] font-semibold text-sm py-2.5 px-4 transition shadow-sm"
      >
        {submitting ? (
          <>
            <Loader2 className="w-4 h-4 animate-spin" />
            Signing in...
          </>
        ) : (
          <>
            Sign In
            <ArrowRight className="w-4 h-4" />
          </>
        )}
      </button>

      <div className="pt-3 border-t border-[#243C52] text-center text-xs text-[#8FA3B8]">
        Don&apos;t have an account?{' '}
        <Link to="/register" className="text-[#00BFA5] font-semibold hover:underline">
          Create Account
        </Link>
      </div>
    </form>
  );
};
