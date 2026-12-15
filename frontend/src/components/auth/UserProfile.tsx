import React, { useEffect, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import {
  AlertCircle,
  Calendar,
  CheckCircle2,
  KeyRound,
  Loader2,
  Mail,
  Send,
  ShieldAlert,
  ShieldCheck,
  User,
} from 'lucide-react';
import { useAuth } from '../../context/AuthContext';
import { authService } from '../../services/authService';
import { extractErrorMessage } from '../../services/api';
import { AuthActionResponse, RecoveryRequestItem } from '../../types/auth';
import { PasswordInput } from './PasswordInput';
import { PasswordStrengthIndicator, evaluatePasswordRules } from './PasswordStrengthIndicator';
import { LogoutButton } from './LogoutButton';

export const UserProfile: React.FC = () => {
  const { user, refreshUser } = useAuth();
  const navigate = useNavigate();

  const [currentPassword, setCurrentPassword] = useState('');
  const [newPassword, setNewPassword] = useState('');
  const [confirmNewPassword, setConfirmNewPassword] = useState('');
  const [pwLoading, setPwLoading] = useState(false);
  const [pwError, setPwError] = useState<string | null>(null);
  const [pwSuccess, setPwSuccess] = useState<string | null>(null);

  const [verifyLoading, setVerifyLoading] = useState(false);
  const [verifyMsg, setVerifyMsg] = useState<AuthActionResponse | null>(null);
  const [verifyError, setVerifyError] = useState<string | null>(null);
  const [revokingSessions, setRevokingSessions] = useState(false);

  // Admin recovery review queue state (only fetched for role === 'admin')
  const [adminRequests, setAdminRequests] = useState<RecoveryRequestItem[]>([]);
  const [adminNotes, setAdminNotes] = useState<Record<number, string>>({});
  const [adminNewEmail, setAdminNewEmail] = useState<Record<number, string>>({});
  const [adminMessage, setAdminMessage] = useState<string | null>(null);
  const [adminError, setAdminError] = useState<string | null>(null);

  useEffect(() => {
    if (!user || user.role !== 'admin') return;
    authService
      .listRecoveryRequests('PENDING')
      .then((res) => setAdminRequests(res.items))
      .catch(() => {});
  }, [user]);

  if (!user) return null;

  const handleRevokeAllSessions = async () => {
    setRevokingSessions(true);
    try {
      await authService.revokeOwnSessions();
      await refreshUser();
      navigate('/login', { replace: true });
    } catch {
      setRevokingSessions(false);
    }
  };

  const handleAdminDecision = async (reqId: number, decision: 'APPROVED' | 'REJECTED') => {
    setAdminError(null);
    setAdminMessage(null);
    try {
      const notes = (adminNotes[reqId] || `Reviewed and ${decision.toLowerCase()} by administrator.`).trim();
      const res = await authService.decideRecoveryRequest(
        reqId,
        decision,
        notes,
        adminNewEmail[reqId]?.trim() || undefined
      );
      setAdminMessage(res.message);
      const updated = await authService.listRecoveryRequests('PENDING');
      setAdminRequests(updated.items);
    } catch (err) {
      setAdminError(extractErrorMessage(err));
    }
  };

  const handlePasswordChange = async (e: React.FormEvent) => {
    e.preventDefault();
    setPwError(null);
    setPwSuccess(null);

    const unmet = evaluatePasswordRules(newPassword).filter((r) => !r.passed);
    if (!currentPassword) {
      setPwError('Current password is required.');
      return;
    }
    if (unmet.length > 0) {
      setPwError(unmet.map((r) => r.label).join('. '));
      return;
    }
    if (newPassword !== confirmNewPassword) {
      setPwError('New password and confirmation do not match.');
      return;
    }

    setPwLoading(true);
    try {
      const res = await authService.changePassword({
        current_password: currentPassword,
        new_password: newPassword,
        confirm_new_password: confirmNewPassword,
      });
      setPwSuccess(res.message);
      setCurrentPassword('');
      setNewPassword('');
      setConfirmNewPassword('');
      await refreshUser();
    } catch (err) {
      setPwError(extractErrorMessage(err));
    } finally {
      setPwLoading(false);
    }
  };

  const handleResendVerification = async () => {
    setVerifyError(null);
    setVerifyLoading(true);
    try {
      const res = await authService.resendVerification(user.email);
      setVerifyMsg(res);
    } catch (err) {
      setVerifyError(extractErrorMessage(err));
    } finally {
      setVerifyLoading(false);
    }
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
      {/* Account Summary Card */}
      <div className="lg:col-span-5 rounded-sm border border-[#243C52] bg-[#102438] overflow-hidden shadow-sm">
        <div className="px-5 py-4 bg-[#142B40] border-b border-[#243C52] flex items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <div className="w-10 h-10 rounded-sm bg-[#00BFA5]/15 border border-[#00BFA5]/40 flex items-center justify-center text-[#00BFA5] font-bold text-sm">
              {user.full_name.slice(0, 2).toUpperCase()}
            </div>
            <div>
              <h2 className="text-sm font-semibold text-[#EAF0F5]">{user.full_name}</h2>
              <p className="text-xs font-mono text-[#8FA3B8]">@{user.username}</p>
            </div>
          </div>

          <span
            className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-sm text-[11px] font-semibold border ${
              user.is_verified
                ? 'bg-[#00BFA5]/15 text-[#00BFA5] border-[#00BFA5]/40'
                : 'bg-[#F0A44B]/15 text-[#F0A44B] border-[#F0A44B]/40'
            }`}
          >
            {user.is_verified ? (
              <CheckCircle2 className="w-3.5 h-3.5" />
            ) : (
              <ShieldAlert className="w-3.5 h-3.5" />
            )}
            {user.is_verified ? 'Verified' : 'Unverified'}
          </span>
        </div>

        <div className="p-5 space-y-4 text-xs">
          <div className="space-y-3">
            <div className="flex items-center justify-between py-2 border-b border-[#243C52]/70">
              <span className="text-[#8FA3B8] flex items-center gap-2">
                <User className="w-3.5 h-3.5 text-[#00BFA5]" />
                Full Name
              </span>
              <span className="font-medium text-[#EAF0F5]">{user.full_name}</span>
            </div>

            <div className="flex items-center justify-between py-2 border-b border-[#243C52]/70">
              <span className="text-[#8FA3B8] flex items-center gap-2">
                <Mail className="w-3.5 h-3.5 text-[#22B8CF]" />
                Email Address
              </span>
              <span className="font-mono text-[#EAF0F5]">{user.email}</span>
            </div>

            <div className="flex items-center justify-between py-2 border-b border-[#243C52]/70">
              <span className="text-[#8FA3B8] flex items-center gap-2">
                <Calendar className="w-3.5 h-3.5 text-[#00BFA5]" />
                Account Created
              </span>
              <span className="font-mono text-[#EAF0F5]">
                {new Date(user.created_at).toLocaleDateString()}
              </span>
            </div>

            <div className="flex items-center justify-between py-2 border-b border-[#243C52]/70">
              <span className="text-[#8FA3B8]">Assigned Role</span>
              <span className="px-2 py-0.5 rounded-xs border border-[#00BFA5]/40 bg-[#00BFA5]/10 font-mono text-[11px] font-semibold uppercase text-[#00BFA5]">
                {user.role || 'analyst'}
              </span>
            </div>

            <div className="flex items-center justify-between py-2 border-b border-[#243C52]/70">
              <span className="text-[#8FA3B8]">Last Sign-In</span>
              <span className="font-mono text-[#EAF0F5]">
                {user.last_login_at ? new Date(user.last_login_at).toLocaleString() : 'Active session'}
              </span>
            </div>
          </div>

          {!user.is_verified && (
            <div className="rounded-sm border border-[#F0A44B]/40 bg-[#F0A44B]/10 p-3.5 space-y-2.5">
              <p className="text-xs text-[#EAF0F5] leading-relaxed">
                Your email address is not yet verified. Verify it to keep account recovery active.
              </p>
              {verifyError && <p className="text-[11px] text-[#EF5350]">{verifyError}</p>}
              {verifyMsg && <p className="text-[11px] text-[#00BFA5]">{verifyMsg.message}</p>}
              {verifyMsg?.development_preview?.verification_token && (
                <div className="pt-1">
                  <Link
                    to={`/verify-email?token=${encodeURIComponent(verifyMsg.development_preview.verification_token)}`}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-sm bg-[#00BFA5] text-[#071321] font-semibold hover:bg-[#00A892] transition"
                  >
                    Verify Email Now (Dev Mode)
                  </Link>
                </div>
              )}
              <button
                type="button"
                onClick={handleResendVerification}
                disabled={verifyLoading}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-sm border border-[#F0A44B]/50 bg-[#0B1B2B] hover:border-[#F0A44B] text-xs font-medium text-[#F0A44B] transition"
              >
                {verifyLoading ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <Send className="w-3.5 h-3.5" />
                )}
                Resend Verification Email
              </button>
            </div>
          )}

          <div className="pt-2 flex flex-wrap items-center justify-between gap-2">
            <button
              type="button"
              onClick={handleRevokeAllSessions}
              disabled={revokingSessions}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-sm border border-[#F0A44B]/40 bg-[#F0A44B]/10 hover:bg-[#F0A44B]/20 text-xs font-semibold text-[#F0A44B] disabled:opacity-60 transition"
            >
              {revokingSessions && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
              Revoke All Active Sessions
            </button>
            <LogoutButton label="Sign Out of Workspace" />
          </div>
        </div>
      </div>

      {/* Change Password Card */}
      <div className="lg:col-span-7 rounded-sm border border-[#243C52] bg-[#102438] overflow-hidden shadow-sm">
        <div className="px-5 py-4 bg-[#142B40] border-b border-[#243C52] flex items-center gap-2">
          <KeyRound className="w-4 h-4 text-[#00BFA5]" />
          <div>
            <h2 className="text-sm font-semibold text-[#EAF0F5]">Change Password</h2>
            <p className="text-[11px] text-[#8FA3B8]">
              Updating your password revokes other signed-in sessions automatically.
            </p>
          </div>
        </div>

        <form onSubmit={handlePasswordChange} className="p-5 space-y-4">
          {pwError && (
            <div className="rounded-sm border border-[#EF5350]/40 bg-[#EF5350]/10 px-3.5 py-2.5 text-xs text-[#EAF0F5] flex items-start gap-2">
              <AlertCircle className="w-4 h-4 text-[#EF5350] shrink-0 mt-0.5" />
              <span>{pwError}</span>
            </div>
          )}
          {pwSuccess && (
            <div className="rounded-sm border border-[#00BFA5]/40 bg-[#00BFA5]/10 px-3.5 py-2.5 text-xs text-[#00BFA5] flex items-center gap-2">
              <CheckCircle2 className="w-4 h-4 shrink-0" />
              <span>{pwSuccess}</span>
            </div>
          )}

          <PasswordInput
            id="profile-current-pw"
            label="Current password"
            value={currentPassword}
            onChange={setCurrentPassword}
            autoComplete="current-password"
            disabled={pwLoading}
          />

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <PasswordInput
              id="profile-new-pw"
              label="New password"
              value={newPassword}
              onChange={setNewPassword}
              autoComplete="new-password"
              disabled={pwLoading}
            />
            <PasswordInput
              id="profile-confirm-pw"
              label="Confirm new password"
              value={confirmNewPassword}
              onChange={setConfirmNewPassword}
              autoComplete="new-password"
              disabled={pwLoading}
            />
          </div>

          <PasswordStrengthIndicator password={newPassword} />

          <div className="flex justify-end">
            <button
              type="submit"
              disabled={pwLoading}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-sm bg-[#00BFA5] hover:bg-[#00A892] disabled:opacity-60 text-[#071321] text-xs font-semibold transition"
            >
              {pwLoading && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
              Update Password
            </button>
          </div>
        </form>
      </div>

      {/* Administrator Recovery Approval Queue */}
      {user.role === 'admin' && (
        <div className="lg:col-span-12 rounded-sm border border-[#243C52] bg-[#102438] overflow-hidden shadow-sm">
          <div className="px-5 py-4 bg-[#142B40] border-b border-[#243C52] flex items-center justify-between">
            <div className="flex items-center gap-2">
              <ShieldCheck className="w-4 h-4 text-[#00BFA5]" />
              <div>
                <h2 className="text-sm font-semibold text-[#EAF0F5]">
                  Administrator Account Recovery Queue
                </h2>
                <p className="text-[11px] text-[#8FA3B8]">
                  Manual review of pending Lost Email and Account Reactivation requests.
                </p>
              </div>
            </div>
            <span className="font-mono text-xs text-[#22B8CF]">
              {adminRequests.length} Pending
            </span>
          </div>

          <div className="p-5 space-y-3 text-xs">
            {adminError && <p className="text-[#EF5350]">{adminError}</p>}
            {adminMessage && <p className="text-[#00BFA5]">{adminMessage}</p>}
            {adminRequests.length === 0 ? (
              <p className="text-[#8FA3B8]">No pending recovery requests.</p>
            ) : (
              adminRequests.map((req) => (
                <div
                  key={req.id}
                  className="rounded-sm border border-[#243C52] bg-[#0B1B2B] p-4 space-y-2.5"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-mono font-semibold text-[#EAF0F5]">
                      #{req.id} · {req.request_type} · {req.submitted_identifier}
                    </span>
                    <span className="font-mono text-[10px] text-[#8FA3B8]">
                      {new Date(req.created_at).toLocaleString()}
                    </span>
                  </div>
                  <p className="text-[#C7D6E4]">{req.reason}</p>
                  {req.contact_email && (
                    <p className="font-mono text-[11px] text-[#22B8CF]">
                      Contact email: {req.contact_email}
                    </p>
                  )}
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 pt-1">
                    <input
                      type="text"
                      placeholder="Reviewer notes"
                      value={adminNotes[req.id] || ''}
                      onChange={(e) =>
                        setAdminNotes((prev) => ({ ...prev, [req.id]: e.target.value }))
                      }
                      className="rounded-sm border border-[#243C52] bg-[#102438] px-2.5 py-1.5 text-xs text-[#EAF0F5]"
                    />
                    {req.request_type === 'LOST_EMAIL' && (
                      <input
                        type="email"
                        placeholder="Verified new email (required to approve)"
                        value={adminNewEmail[req.id] || ''}
                        onChange={(e) =>
                          setAdminNewEmail((prev) => ({ ...prev, [req.id]: e.target.value }))
                        }
                        className="rounded-sm border border-[#243C52] bg-[#102438] px-2.5 py-1.5 text-xs text-[#EAF0F5]"
                      />
                    )}
                  </div>
                  <div className="flex gap-2">
                    <button
                      type="button"
                      onClick={() => handleAdminDecision(req.id, 'APPROVED')}
                      className="px-3 py-1 rounded-sm bg-[#00BFA5] text-[#071321] font-semibold"
                    >
                      Approve
                    </button>
                    <button
                      type="button"
                      onClick={() => handleAdminDecision(req.id, 'REJECTED')}
                      className="px-3 py-1 rounded-sm border border-[#EF5350]/50 text-[#EF5350]"
                    >
                      Reject
                    </button>
                  </div>
                </div>
              ))
            )}
          </div>
        </div>
      )}
    </div>
  );
};
