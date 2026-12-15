import React, { useState } from 'react';
import { Eye, EyeOff, Lock } from 'lucide-react';

export interface PasswordInputProps {
  id: string;
  label: string;
  value: string;
  onChange: (value: string) => void;
  placeholder?: string;
  autoComplete?: string;
  required?: boolean;
  error?: string | null;
  disabled?: boolean;
}

export const PasswordInput: React.FC<PasswordInputProps> = ({
  id,
  label,
  value,
  onChange,
  placeholder = 'Enter password',
  autoComplete = 'current-password',
  required = true,
  error,
  disabled = false,
}) => {
  const [visible, setVisible] = useState(false);

  return (
    <div className="space-y-1.5">
      <label htmlFor={id} className="block text-xs font-medium text-[#EAF0F5]">
        {label}
        {required && <span className="text-[#EF5350] ml-1">*</span>}
      </label>
      <div className="relative">
        <Lock className="w-4 h-4 text-[#8FA3B8] absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
        <input
          id={id}
          type={visible ? 'text' : 'password'}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          placeholder={placeholder}
          autoComplete={autoComplete}
          required={required}
          disabled={disabled}
          aria-invalid={Boolean(error)}
          aria-describedby={error ? `${id}-error` : undefined}
          className={`w-full rounded-sm border bg-[#0B1B2B] pl-9 pr-10 py-2.5 text-sm text-[#EAF0F5] placeholder-[#8FA3B8]/60 focus:outline-none focus:ring-1 transition ${
            error
              ? 'border-[#EF5350] focus:border-[#EF5350] focus:ring-[#EF5350]/40'
              : 'border-[#243C52] focus:border-[#00BFA5] focus:ring-[#00BFA5]/40'
          }`}
        />
        <button
          type="button"
          onClick={() => setVisible((v) => !v)}
          disabled={disabled}
          aria-label={visible ? `Hide ${label.toLowerCase()}` : `Show ${label.toLowerCase()}`}
          className="absolute right-2.5 top-1/2 -translate-y-1/2 p-1 rounded-sm text-[#8FA3B8] hover:text-[#EAF0F5] focus:outline-none focus:ring-1 focus:ring-[#00BFA5] transition"
        >
          {visible ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
        </button>
      </div>
      {error && (
        <p id={`${id}-error`} className="text-[11px] text-[#EF5350]">
          {error}
        </p>
      )}
    </div>
  );
};
