import React, { useState, Suspense, lazy } from 'react';
import { CreditCard, Lock, CheckCircle2, Info } from 'lucide-react';
import { StatCard } from '../components/common/StatCard';
import { LoadingSpinner } from '../components/common/LoadingSpinner';

const LazyPaymentCard3D = lazy(() => import('../components/instruments/PaymentCard3D'));

export const PaymentInstruments: React.FC = () => {
  const [selectedRail, setSelectedRail] = useState<string>('bank_account');

  const instrumentCategories = [
    {
      id: 'bank_account',
      title: 'UPI Bank-Account Payments (Savings / Current)',
      rail: 'IMPS / NPCI Direct Account Settlement',
      tag: 'PRIMARY RAIL',
      tagColor: 'teal',
      instrumentType: 'UPI Bank Account' as const,
      bankLabel: 'STATE BANK OF INDIA',
      railLabel: 'UPI DIRECT',
      vpaHandle: 'payer.sample@oksbi',
      description:
        'Instant account-to-account settlement via NPCI switch. Most UPI transactions settle directly between linked bank accounts without involving a debit or credit card.',
      typicalLimits: '₹1,00,000 per 24 hours (standard)',
      riskIndicators: [
        'High balance utilization (> 90% of account balance drained in 1 hour)',
        'Rapid velocity burst (3+ high-value transactions within 10 minutes)',
        'Nocturnal execution window (23:00 – 05:00 IST)',
      ],
    },
    {
      id: 'vpa_id',
      title: 'UPI IDs / Virtual Payment Addresses (VPAs)',
      rail: 'NPCI Central Mapper Directory',
      tag: 'ALIAS LAYER',
      tagColor: 'cyan',
      instrumentType: 'UPI Bank Account' as const,
      bankLabel: 'HDFC BANK PSP',
      railLabel: 'VPA ALIAS',
      vpaHandle: 'merchant.sample@okhdfcbank',
      description:
        'Alphanumeric payment aliases resolved in real time by the beneficiary PSP, abstracting raw account identifiers from payers and merchants.',
      typicalLimits: 'Platform & merchant-tier dependent',
      riskIndicators: [
        'Newly created beneficiary VPA (< 15 days account age)',
        'Elevated receiver inflow-to-outflow ratio / high distinct sender fan-in',
        'First-ever interaction combined with urgent collect mandate',
      ],
    },
    {
      id: 'rupay_credit',
      title: 'RuPay Credit Card on UPI (P2M Metadata)',
      rail: 'NPCI Revolving Credit Rail (Merchant QR/Intent)',
      tag: 'CREDIT ON UPI',
      tagColor: 'amber',
      instrumentType: 'RuPay Credit on UPI' as const,
      bankLabel: 'ICICI RUPAY SELECT',
      railLabel: 'RuPay UPI',
      vpaHandle: 'credit.sample@okicici',
      description:
        'Tokenized RuPay credit facility linked to UPI handles strictly for P2M merchant checkout. No card PAN, CVV, or expiry date is collected or passed to ML models.',
      typicalLimits: 'Revolving credit limit or ₹2,00,000 / txn',
      riskIndicators: [
        'Sudden high-ratio credit utilization from unrecognized device',
        'Rooted or emulator Android environment during merchant intent flow',
        'Unusual MCC switch combined with VPN/proxy IP telemetry',
      ],
    },
    {
      id: 'mandates',
      title: 'Recurring Mandates & Linked Bank Rails',
      rail: 'UPI AutoPay Pre-Authorized Mandate',
      tag: 'MANDATE RAIL',
      tagColor: 'slate',
      instrumentType: 'UPI AutoPay Mandate' as const,
      bankLabel: 'AXIS BANK MANDATE',
      railLabel: 'AUTOPAY',
      vpaHandle: 'autopay.sample@okaxis',
      description:
        'Pre-authorized recurring debit mandates for utilities, subscriptions, and SIPs. Monitored via behavioral step velocity and collect-mandate channel features.',
      typicalLimits: 'Up to ₹15,000 per mandate without per-debit PIN',
      riskIndicators: [
        'Immediate high-value execution following first-time mandate approval',
        'High geo-distance jump or impossible travel speed between consecutive steps',
        'Multiple distinct user accounts registered on same device fingerprint',
      ],
    },
  ];

  const current = instrumentCategories.find((i) => i.id === selectedRail) || instrumentCategories[0];

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-end justify-between border-b border-[#243C52] pb-5 gap-4">
        <div>
          <span className="font-mono text-[10px] uppercase tracking-widest text-[#00BFA5] block mb-1">
            Payment Instrument Intelligence // Section 08
          </span>
          <h1 className="text-2xl font-bold tracking-tight text-[#EAF0F5]">
            UPI Payment Instrument &amp; Rail Metadata
          </h1>
          <p className="text-xs text-[#8FA3B8] mt-1 max-w-3xl leading-relaxed">
            Supported UPI instrument architecture across bank-account payments, VPAs, RuPay credit-on-UPI rails, and recurring mandates.
          </p>
        </div>
        <span className="px-2.5 py-1 rounded-sm bg-[#102438] border border-[#243C52] text-xs font-mono text-[#00BFA5]">
          Non-Credential Metadata Only
        </span>
      </div>

      {/* Zero Sensitive Credential Notice */}
      <div className="rounded-sm border border-[#00BFA5]/35 bg-[#00BFA5]/10 p-4 text-xs text-[#EAF0F5]">
        <div className="flex items-start gap-3">
          <Lock className="w-5 h-5 text-[#00BFA5] shrink-0 mt-0.5" />
          <div className="space-y-1">
            <h4 className="font-semibold text-xs text-[#00BFA5] uppercase tracking-wider font-mono">
              Strict Zero-Credential Security &amp; Schema Compliance
            </h4>
            <p className="text-[#8FA3B8] text-[11px] leading-relaxed">
              Not every UPI transaction involves a debit or credit card — the majority settle directly via linked bank accounts and VPAs. This platform{' '}
              <strong className="text-[#EAF0F5]">never requests, stores, or transmits full card numbers (PAN), CVV, UPI PIN, OTP, or banking passwords</strong>, and never injects fabricated card fields into the frozen 47-feature ML pipeline.
            </p>
          </div>
        </div>
      </div>

      {/* Instrument Summary Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard title="Primary Rail" value="Bank Account" subtitle="Direct A2A via NPCI Switch" accent="teal" />
        <StatCard title="Alias Directory" value="UPI ID / VPA" subtitle="PSP Handle Resolution" accent="cyan" />
        <StatCard title="Card-on-UPI" value="RuPay Credit" subtitle="Tokenized P2M Merchant Rail" accent="amber" />
        <StatCard title="Credential Storage" value="Zero Secrets" subtitle="No PAN / CVV / PIN / OTP" accent="teal" />
      </div>

      {/* Main Split: Selector + 3D Illustrative Token */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-7 rounded-sm border border-[#243C52] bg-[#102438] p-5 space-y-4">
          <div className="border-b border-[#243C52] pb-3 flex items-center justify-between">
            <div>
              <span className="font-mono text-[10px] uppercase text-[#00BFA5]">Supported Metadata</span>
              <h3 className="text-sm font-semibold text-[#EAF0F5] mt-0.5">UPI Payment Instrument Rails</h3>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
            {instrumentCategories.map((inst) => (
              <button
                key={inst.id}
                type="button"
                onClick={() => setSelectedRail(inst.id)}
                className={`p-3 rounded-sm border text-left transition ${
                  selectedRail === inst.id
                    ? 'border-[#00BFA5] bg-[#00BFA5]/10 text-[#EAF0F5]'
                    : 'border-[#243C52] bg-[#142B40]/60 text-[#8FA3B8] hover:border-[#00BFA5]/40 hover:text-[#EAF0F5]'
                }`}
              >
                <div className="flex items-center justify-between mb-1">
                  <span className="font-medium text-xs text-[#EAF0F5]">{inst.title.split('(')[0]}</span>
                  <span className="text-[9px] font-mono px-1.5 py-0.2 rounded-xs bg-[#0B1B2B] text-[#00BFA5]">
                    {inst.tag}
                  </span>
                </div>
                <p className="text-[11px] text-[#8FA3B8] line-clamp-1">{inst.rail}</p>
              </button>
            ))}
          </div>

          <div className="rounded-sm border border-[#243C52] bg-[#142B40] p-4 space-y-4 text-xs">
            <div>
              <h4 className="font-semibold text-sm text-[#00BFA5] flex items-center gap-2">
                <CreditCard className="w-4 h-4 text-[#00BFA5]" />
                {current.title}
              </h4>
              <p className="text-[#8FA3B8] text-xs mt-1 leading-relaxed">{current.description}</p>
            </div>

            <div className="grid grid-cols-2 gap-3 pt-3 border-t border-[#243C52] font-mono">
              <div>
                <span className="text-[10px] text-[#8FA3B8] uppercase">Settlement Rail:</span>
                <p className="text-xs text-[#EAF0F5] mt-0.5">{current.rail}</p>
              </div>
              <div>
                <span className="text-[10px] text-[#8FA3B8] uppercase">Standard Limit:</span>
                <p className="text-xs text-[#EAF0F5] mt-0.5">{current.typicalLimits}</p>
              </div>
            </div>

            <div className="space-y-2 pt-3 border-t border-[#243C52]">
              <span className="font-mono text-[10px] text-[#EF5350] uppercase font-semibold">
                Behavioral Signals Monitored (47-Feature Schema):
              </span>
              <ul className="space-y-1.5 text-[11px] text-[#EAF0F5]">
                {current.riskIndicators.map((risk, idx) => (
                  <li key={idx} className="flex items-start gap-2">
                    <span className="w-1.5 h-1.5 rounded-full bg-[#EF5350] mt-1.5 shrink-0" />
                    <span>{risk}</span>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </div>

        {/* Right: Interactive 3D Illustrative Card Visual */}
        <div className="lg:col-span-5 rounded-sm border border-[#243C52] bg-[#102438] p-5 space-y-4">
          <div className="border-b border-[#243C52] pb-3">
            <span className="font-mono text-[10px] uppercase text-[#F0A44B]">
              Illustrative 3D Visualization
            </span>
            <h3 className="text-sm font-semibold text-[#EAF0F5] mt-0.5">
              Tokenized Instrument Preview
            </h3>
            <p className="text-[11px] text-[#8FA3B8] mt-0.5">
              Drag to rotate 3D illustrative token. Displayed strictly for conceptual metadata education—no real payment-instrument credentials exist.
            </p>
          </div>

          <Suspense
            fallback={
              <div className="h-56 flex items-center justify-center bg-[#071321] border border-[#243C52] rounded-sm">
                <LoadingSpinner size="sm" message="Loading 3D Token Preview..." />
              </div>
            }
          >
            <LazyPaymentCard3D
              bankLabel={current.bankLabel}
              railLabel={current.railLabel}
              vpaHandle={current.vpaHandle}
              instrumentType={current.instrumentType}
            />
          </Suspense>

          <div className="p-3 rounded-sm bg-[#142B40] border border-[#243C52] text-[11px] text-[#8FA3B8] flex items-start gap-2">
            <Info className="w-4 h-4 text-[#22B8CF] shrink-0 mt-0.5" />
            <span>
              PostgreSQL stores only <code className="text-[#EAF0F5]">transaction_channel</code>,{' '}
              <code className="text-[#EAF0F5]">transaction_type</code>,{' '}
              <code className="text-[#EAF0F5]">sender_bank</code>, and{' '}
              <code className="text-[#EAF0F5]">receiver_bank</code>.
            </span>
          </div>

          <div className="space-y-1.5 text-xs">
            <div className="flex items-center gap-2 p-2 rounded-sm bg-[#142B40] border border-[#243C52] text-[#EAF0F5]">
              <CheckCircle2 className="w-3.5 h-3.5 text-[#00BFA5] shrink-0" />
              <span>SIM-Device hardware fingerprint binding</span>
            </div>
            <div className="flex items-center gap-2 p-2 rounded-sm bg-[#142B40] border border-[#243C52] text-[#EAF0F5]">
              <CheckCircle2 className="w-3.5 h-3.5 text-[#00BFA5] shrink-0" />
              <span>Zero storage of PAN, CVV, UPI PIN, or OTP</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
