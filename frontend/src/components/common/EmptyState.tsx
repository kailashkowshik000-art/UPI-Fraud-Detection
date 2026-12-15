import React from 'react';
import { Button } from './Button';
import { Inbox } from 'lucide-react';

interface EmptyStateProps {
  title: string;
  message?: string;
  description?: string;
  icon?: any;
  actionText?: string;
  onAction?: () => void;
  className?: string;
}

export const EmptyState: React.FC<EmptyStateProps> = ({
  title,
  message,
  description,
  icon,
  actionText,
  onAction,
  className = '',
}) => {
  const displayMsg = message || description;

  const renderIcon = () => {
    if (React.isValidElement(icon)) return icon;
    return <Inbox className="h-8 w-8 text-[#8FA3B8]/60" />;
  };

  return (
    <div
      className={`flex flex-col items-center justify-center p-8 text-center rounded-md border border-dashed border-border bg-surface/50 ${className}`}
    >
      <div className="rounded-sm border border-border-subtle bg-surface-elevated p-3 text-text-secondary">
        {renderIcon()}
      </div>
      <h3 className="mt-3 text-sm font-medium tracking-tight text-text-primary">
        {title}
      </h3>
      {displayMsg && (
        <p className="mt-1 text-xs text-text-secondary max-w-sm leading-relaxed">
          {displayMsg}
        </p>
      )}
      {actionText && onAction && (
        <div className="mt-4">
          <Button variant="primary" size="sm" onClick={onAction}>
            {actionText}
          </Button>
        </div>
      )}
    </div>
  );
};
