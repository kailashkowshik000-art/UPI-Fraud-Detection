import React from 'react';
import { Link, useLocation } from 'react-router-dom';
import { ArrowLeft, ShieldAlert, Lock } from 'lucide-react';
import { useAuth } from '../context/AuthContext';

export const UnauthorizedPage: React.FC = () => {
  const { user } = useAuth();
  const location = useLocation();
  const state = (location.state as {
    from?: string;
    requiredRoles?: string[];
    currentRole?: string;
  } | null) || null;

  const currentRole = (state?.currentRole || user?.role || 'viewer').toUpperCase();
  const requiredRoles = state?.requiredRoles?.map((r) => r.toUpperCase()) || ['ADMIN'];

  return (
    <div className="min-h-[65vh] flex items-center justify-center p-4">
      <div className="max-w-lg w-full rounded-sm border border-[#EF5350]/40 bg-[#102438] p-6 space-y-5 shadow-xl">
        <div className="flex items-start gap-3">
          <div className="w-11 h-11 rounded-sm bg-[#EF5350]/15 border border-[#EF5350]/40 flex items-center justify-center shrink-0">
            <Lock className="w-5 h-5 text-[#EF5350]" />
          </div>
          <div>
            <span className="font-mono text-[10px] uppercase tracking-widest text-[#EF5350] block">
              HTTP 403 // Role Authorization Denied
            </span>
            <h1 className="text-xl font-bold text-[#EAF0F5] mt-0.5">
              Insufficient Permissions
            </h1>
            <p className="text-xs text-[#8FA3B8] mt-1 leading-relaxed">
              Your active account role does not permit access to{' '}
              <span className="font-mono text-[#EAF0F5]">
                {state?.from || 'this restricted workspace module'}
              </span>
              .
            </p>
          </div>
        </div>

        <div className="rounded-sm border border-[#243C52] bg-[#0B1B2B] p-4 space-y-2 text-xs font-mono">
          <div className="flex items-center justify-between">
            <span className="text-[#8FA3B8]">Your Active Role:</span>
            <span className="px-2 py-0.5 rounded-xs bg-[#F0A44B]/15 text-[#F0A44B] border border-[#F0A44B]/40 font-semibold">
              {currentRole}
            </span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-[#8FA3B8]">Permitted Roles:</span>
            <span className="text-[#00BFA5] font-semibold">{requiredRoles.join(' / ')}</span>
          </div>
        </div>

        <div className="flex items-center justify-between pt-2">
          <span className="inline-flex items-center gap-1.5 text-[11px] text-[#8FA3B8]">
            <ShieldAlert className="w-3.5 h-3.5 text-[#F0A44B]" />
            Denied attempts are recorded in security audit logs.
          </span>
          <Link
            to="/dashboard"
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-sm bg-[#00BFA5] text-[#071321] text-xs font-semibold hover:bg-[#00A892] transition"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            Return to Overview
          </Link>
        </div>
      </div>
    </div>
  );
};
