import React, { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react';
import { AlertCircle, AlertTriangle, CheckCircle2, Info, X } from 'lucide-react';

export type ToastVariant = 'success' | 'error' | 'warning' | 'info';

export interface ToastInput {
  variant?: ToastVariant;
  title?: string;
  message: string;
  durationMs?: number;
}

interface ToastItem extends Required<Pick<ToastInput, 'variant' | 'message'>> {
  id: string;
  title?: string;
}

interface ToastContextValue {
  addToast: (toast: ToastInput) => string;
  dismissToast: (id: string) => void;
  success: (message: string, title?: string) => string;
  error: (message: string, title?: string) => string;
  warning: (message: string, title?: string) => string;
  info: (message: string, title?: string) => string;
}

const ToastContext = createContext<ToastContextValue | undefined>(undefined);

const VARIANT_STYLES: Record<
  ToastVariant,
  { border: string; accent: string; icon: React.ComponentType<{ className?: string }> }
> = {
  success: {
    border: 'border-l-2 border-l-[var(--color-teal)]',
    accent: 'text-[var(--color-teal)]',
    icon: CheckCircle2,
  },
  error: {
    border: 'border-l-2 border-l-[var(--color-danger)]',
    accent: 'text-[var(--color-danger)]',
    icon: AlertCircle,
  },
  warning: {
    border: 'border-l-2 border-l-[var(--color-amber)]',
    accent: 'text-[var(--color-amber)]',
    icon: AlertTriangle,
  },
  info: {
    border: 'border-l-2 border-l-[var(--color-cyan)]',
    accent: 'text-[var(--color-cyan)]',
    icon: Info,
  },
};

export const ToastProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [toasts, setToasts] = useState<ToastItem[]>([]);
  const timersRef = useRef<Map<string, number>>(new Map());

  const dismissToast = useCallback((id: string) => {
    const timer = timersRef.current.get(id);
    if (timer !== undefined) {
      window.clearTimeout(timer);
      timersRef.current.delete(id);
    }
    setToasts((prev) => prev.filter((item) => item.id !== id));
  }, []);

  useEffect(() => {
    const timers = timersRef.current;
    return () => {
      timers.forEach((timerId) => window.clearTimeout(timerId));
      timers.clear();
    };
  }, []);

  const addToast = useCallback(
    ({ variant = 'info', title, message, durationMs = 5000 }: ToastInput): string => {
      const id = `toast_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
      setToasts((prev) => [...prev.slice(-4), { id, variant, title, message }]);

      if (durationMs > 0) {
        const timer = window.setTimeout(() => {
          dismissToast(id);
        }, durationMs);
        timersRef.current.set(id, timer);
      }
      return id;
    },
    [dismissToast]
  );

  const success = useCallback(
    (message: string, title?: string) => addToast({ variant: 'success', title, message }),
    [addToast]
  );
  const error = useCallback(
    (message: string, title?: string) => addToast({ variant: 'error', title, message, durationMs: 7000 }),
    [addToast]
  );
  const warning = useCallback(
    (message: string, title?: string) => addToast({ variant: 'warning', title, message }),
    [addToast]
  );
  const info = useCallback(
    (message: string, title?: string) => addToast({ variant: 'info', title, message }),
    [addToast]
  );

  return (
    <ToastContext.Provider value={{ addToast, dismissToast, success, error, warning, info }}>
      {children}

      {toasts.length > 0 && (
        <div
          aria-label="Notifications"
          className="fixed bottom-4 right-4 z-50 flex w-full max-w-sm flex-col gap-2.5 px-4 sm:px-0 pointer-events-none"
        >
          {toasts.map((item) => {
            const style = VARIANT_STYLES[item.variant];
            const Icon = style.icon;
            const isError = item.variant === 'error';

            return (
              <div
                key={item.id}
                role={isError ? 'alert' : 'status'}
                aria-live={isError ? 'assertive' : 'polite'}
                className={`pointer-events-auto aml-dropdown-surface flex items-start gap-3 p-3.5 ${style.border}`}
              >
                <Icon className={`mt-0.5 h-4 w-4 shrink-0 ${style.accent}`} aria-hidden="true" />
                <div className="min-w-0 flex-1 text-xs">
                  {item.title && (
                    <p className="font-semibold text-[var(--color-text-primary)]">{item.title}</p>
                  )}
                  <p className="text-[var(--color-text-secondary)] leading-relaxed break-words">
                    {item.message}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => dismissToast(item.id)}
                  aria-label="Dismiss notification"
                  className="min-h-[30px] min-w-[30px] inline-flex items-center justify-center rounded-sm text-[var(--color-text-secondary)] hover:bg-[var(--color-surface-elevated)] hover:text-[var(--color-text-primary)] transition shrink-0"
                >
                  <X className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
              </div>
            );
          })}
        </div>
      )}
    </ToastContext.Provider>
  );
};

export function useToast(): ToastContextValue {
  const ctx = useContext(ToastContext);
  if (!ctx) {
    throw new Error('useToast must be used within a ToastProvider.');
  }
  return ctx;
}
