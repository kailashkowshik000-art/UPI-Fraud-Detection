import React from 'react';

interface BadgeProps {
  variant: 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL' | 'OPEN' | 'UNDER_REVIEW' | 'RESOLVED' | 'FALSE_POSITIVE' | 'GENUINE' | 'FRAUD' | 'default';
  label?: string;
  className?: string;
}

export const Badge: React.FC<BadgeProps> = ({ variant, label, className = '' }) => {
  const text = label || variant;

  const getStyles = () => {
    switch (variant) {
      case 'CRITICAL':
      case 'FRAUD':
      case 'OPEN':
        return 'bg-fraud/15 text-fraud border-fraud/40';
      case 'HIGH':
        return 'bg-fraud/10 text-[#FF8583] border-fraud/35';
      case 'MEDIUM':
        return 'bg-amber/15 text-amber border-amber/40';
      case 'UNDER_REVIEW':
        return 'bg-cyan/15 text-cyan border-cyan/40';
      case 'LOW':
      case 'GENUINE':
      case 'RESOLVED':
        return 'bg-teal/15 text-teal border-teal/40';
      case 'FALSE_POSITIVE':
        return 'bg-text-secondary/15 text-text-secondary border-text-secondary/35';
      default:
        return 'bg-surface-elevated text-text-primary border-border';
    }
  };

  return (
    <span
      className={`inline-flex items-center px-2 py-0.5 rounded-sm text-[10px] font-mono font-medium tracking-wider uppercase border ${getStyles()} ${className}`}
    >
      {text.replace(/_/g, ' ')}
    </span>
  );
};

export const RiskBadge: React.FC<{ level: string; className?: string }> = ({ level, className }) => (
  <Badge variant={(level || 'LOW') as any} className={className} />
);

export const AlertStatusBadge: React.FC<{ status: string; className?: string }> = ({ status, className }) => (
  <Badge variant={(status || 'OPEN') as any} className={className} />
);
