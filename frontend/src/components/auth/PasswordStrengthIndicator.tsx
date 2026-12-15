import React from 'react';
import { Check, Circle } from 'lucide-react';

export interface PasswordStrengthIndicatorProps {
  password: string;
}

export function evaluatePasswordRules(password: string) {
  return [
    { key: 'length', label: 'At least 8 characters', passed: password.length >= 8 },
    { key: 'upper', label: 'One uppercase letter (A–Z)', passed: /[A-Z]/.test(password) },
    { key: 'lower', label: 'One lowercase letter (a–z)', passed: /[a-z]/.test(password) },
    { key: 'digit', label: 'One number (0–9)', passed: /[0-9]/.test(password) },
    { key: 'special', label: 'One special character (!@#$...)', passed: /[^A-Za-z0-9]/.test(password) },
  ];
}

export const PasswordStrengthIndicator: React.FC<PasswordStrengthIndicatorProps> = ({ password }) => {
  const rules = evaluatePasswordRules(password);
  const score = rules.filter((r) => r.passed).length;

  const strengthMeta =
    score <= 1
      ? { label: 'Very Weak', color: '#EF5350', textClass: 'text-[#EF5350]' }
      : score === 2
        ? { label: 'Weak', color: '#F0A44B', textClass: 'text-[#F0A44B]' }
        : score <= 4
          ? { label: 'Fair', color: '#22B8CF', textClass: 'text-[#22B8CF]' }
          : { label: 'Strong', color: '#00BFA5', textClass: 'text-[#00BFA5]' };

  return (
    <div className="rounded-sm border border-[#243C52] bg-[#0B1B2B]/90 p-3 space-y-2.5">
      <div className="flex items-center justify-between text-[11px]">
        <span className="text-[#8FA3B8]">Password strength</span>
        <span className={`font-mono font-semibold ${password ? strengthMeta.textClass : 'text-[#8FA3B8]'}`}>
          {password ? strengthMeta.label : 'Enter password'}
        </span>
      </div>

      <div className="grid grid-cols-5 gap-1.5" aria-hidden="true">
        {[1, 2, 3, 4, 5].map((step) => (
          <div
            key={step}
            className="h-1.5 rounded-xs transition-all duration-200"
            style={{
              backgroundColor: password && score >= step ? strengthMeta.color : '#1C3247',
            }}
          />
        ))}
      </div>

      <ul className="grid grid-cols-1 sm:grid-cols-2 gap-1 text-[11px]">
        {rules.map((r) => (
          <li
            key={r.key}
            className={`flex items-center gap-1.5 ${
              r.passed ? 'text-[#00BFA5]' : 'text-[#8FA3B8]'
            }`}
          >
            {r.passed ? (
              <Check className="w-3.5 h-3.5 shrink-0 text-[#00BFA5]" />
            ) : (
              <Circle className="w-3 h-3 shrink-0 text-[#8FA3B8]/60" />
            )}
            <span>{r.label}</span>
          </li>
        ))}
      </ul>
    </div>
  );
};
