import React from 'react';
import { ShieldAlert, ShieldCheck, LockKeyhole, Activity } from 'lucide-react';

interface AuthShellProps {
  title: string;
  subtitle: string;
  children: React.ReactNode;
}

export const AuthShell: React.FC<AuthShellProps> = ({ title, subtitle, children }) => {
  return (
    <div className="min-h-screen bg-[#071321] text-[#EAF0F5] relative overflow-hidden flex flex-col justify-between">
      {/* Subtle fintech grid + radial accents */}
      <div
        className="pointer-events-none absolute inset-0 opacity-35"
        style={{
          backgroundImage:
            'radial-gradient(circle at 18% 20%, rgba(0, 191, 165, 0.14), transparent 42%), radial-gradient(circle at 82% 80%, rgba(34, 184, 207, 0.12), transparent 45%)',
        }}
      />

      <main className="relative z-10 flex-1 flex items-center justify-center px-4 py-8 lg:px-8">
        <div className="w-full max-w-5xl grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
          {/* Left Security Briefing Panel */}
          <div className="lg:col-span-5 space-y-6">
            <div className="inline-flex items-center gap-3">
              <div className="w-11 h-11 rounded-sm bg-[#102438] border border-[#243C52] flex items-center justify-center shadow-sm">
                <ShieldAlert className="w-6 h-6 text-[#00BFA5]" />
              </div>
              <div>
                <div className="flex items-center gap-2">
                  <span className="font-heading font-bold text-base tracking-wide text-[#EAF0F5]">
                    UPI FRAUD INTELLIGENCE
                  </span>
                  <span className="text-[10px] font-mono px-1.5 py-0.5 rounded-xs bg-[#00BFA5]/15 text-[#00BFA5] border border-[#00BFA5]/30">
                    AML SECURE
                  </span>
                </div>
                <p className="text-xs text-[#8FA3B8]">
                  Transaction Risk Scoring &amp; Investigation Command Centre
                </p>
              </div>
            </div>

            <div className="rounded-sm border border-[#243C52] bg-[#0B1B2B]/90 p-5 space-y-4">
              <h2 className="text-sm font-semibold text-[#EAF0F5]">
                Protected Analytical Workspace
              </h2>
              <p className="text-xs text-[#8FA3B8] leading-relaxed">
                Sign in with your verified investigator account to access real-time UPI fraud scoring, plain-English explanations, incident alerts, and isolated ML experimentation labs.
              </p>

              <div className="space-y-3 pt-1">
                <div className="flex items-start gap-2.5 text-xs">
                  <LockKeyhole className="w-4 h-4 text-[#00BFA5] shrink-0 mt-0.5" />
                  <div>
                    <span className="font-medium text-[#EAF0F5] block">Session &amp; CSRF Protection</span>
                    <span className="text-[11px] text-[#8FA3B8]">
                      HttpOnly cookie sessions validated server-side against PostgreSQL.
                    </span>
                  </div>
                </div>
                <div className="flex items-start gap-2.5 text-xs">
                  <ShieldCheck className="w-4 h-4 text-[#22B8CF] shrink-0 mt-0.5" />
                  <div>
                    <span className="font-medium text-[#EAF0F5] block">Verified Investigation Access</span>
                    <span className="text-[11px] text-[#8FA3B8]">
                      Protected endpoints enforce backend authorization on every request.
                    </span>
                  </div>
                </div>
                <div className="flex items-start gap-2.5 text-xs">
                  <Activity className="w-4 h-4 text-[#00BFA5] shrink-0 mt-0.5" />
                  <div>
                    <span className="font-medium text-[#EAF0F5] block">Full Model &amp; Alert Suite</span>
                    <span className="text-[11px] text-[#8FA3B8]">
                      Real-time scoring, batch CSV auditing, and 3D entity network graphs.
                    </span>
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* Right Form Container */}
          <div className="lg:col-span-7">
            <div className="rounded-sm border border-[#243C52] bg-[#102438] shadow-xl overflow-hidden">
              <div className="px-6 py-5 bg-[#142B40] border-b border-[#243C52]">
                <h1 className="text-lg font-bold tracking-tight text-[#EAF0F5]">{title}</h1>
                <p className="text-xs text-[#8FA3B8] mt-1">{subtitle}</p>
              </div>
              <div className="p-6">{children}</div>
            </div>
          </div>
        </div>
      </main>

      <footer className="relative z-10 px-6 py-4 border-t border-[#243C52]/70 text-center text-[11px] text-[#8FA3B8]">
        UPI Fraud Detection System · PostgreSQL 18 Authenticated Command Centre
      </footer>
    </div>
  );
};
