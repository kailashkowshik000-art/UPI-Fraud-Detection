import React from 'react';
import { AlertCircle, RefreshCw, X } from 'lucide-react';

interface ErrorBannerProps {
  message: string;
  onDismiss?: () => void;
  onRetry?: () => void;
  className?: string;
}

export const ErrorBanner: React.FC<ErrorBannerProps> = ({
  message,
  onDismiss,
  onRetry,
  className = '',
}) => {
  return (
    <div
      role="alert"
      className={`flex items-start justify-between gap-3 rounded-sm border border-fraud/40 bg-fraud/10 p-3.5 text-text-primary ${className}`}
    >
      <div className="flex items-start gap-2.5 min-w-0">
        <AlertCircle className="h-4 w-4 shrink-0 mt-0.5 text-fraud" aria-hidden="true" />
        <p className="text-xs font-medium leading-relaxed text-[#FF8583]">{message}</p>
      </div>
      <div className="flex items-center gap-1.5 shrink-0">
        {onRetry && (
          <button
            type="button"
            onClick={onRetry}
            className="inline-flex min-h-[34px] items-center gap-1.5 rounded-sm border border-teal/35 bg-surface-elevated/80 px-2.5 py-1 text-[11px] font-mono font-medium text-teal hover:bg-surface-elevated transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal"
          >
            <RefreshCw className="h-3 w-3" aria-hidden="true" /> Retry
          </button>
        )}
        {onDismiss && (
          <button
            type="button"
            onClick={onDismiss}
            className="inline-flex min-h-[34px] min-w-[34px] items-center justify-center rounded-sm text-text-secondary hover:bg-surface-elevated/70 hover:text-text-primary transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal"
            aria-label="Dismiss error"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        )}
      </div>
    </div>
  );
};
