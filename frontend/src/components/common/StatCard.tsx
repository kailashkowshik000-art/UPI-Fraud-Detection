import React from 'react';
import { Skeleton } from './Skeleton';

interface StatCardProps {
  title: string;
  value: string | number;
  subtitle?: string;
  subtext?: string;
  icon?: any;
  trend?: string;
  trendDirection?: 'up' | 'down' | 'neutral';
  accentColor?: 'teal' | 'cyan' | 'amber' | 'red' | 'burgundy' | 'champagne' | 'charcoal' | 'green' | 'slate' | 'emerald' | 'rose' | 'gold';
  accent?: string;
  loading?: boolean;
  className?: string;
  large?: boolean;
}

export const StatCard: React.FC<StatCardProps> = ({
  title,
  value,
  subtitle,
  subtext,
  icon,
  trend,
  trendDirection = 'neutral',
  accentColor,
  accent,
  loading = false,
  className = '',
  large = false,
}) => {
  const displaySubtext = subtitle || subtext;
  const effectiveAccent = (accent || accentColor || 'slate') as string;

  const renderIcon = () => {
    if (React.isValidElement(icon)) return icon;
    if (icon) {
      const IconComponent = icon as React.ComponentType<{ className?: string }>;
      return <IconComponent className="w-4 h-4 text-text-secondary" />;
    }
    return null;
  };

  const getAccentBar = () => {
    switch (effectiveAccent) {
      case 'red':
      case 'fraud':
      case 'burgundy':
      case 'rose':
        return 'border-l-2 border-l-fraud';
      case 'amber':
      case 'gold':
      case 'champagne':
        return 'border-l-2 border-l-amber';
      case 'teal':
      case 'cyan':
      case 'green':
      case 'emerald':
        return 'border-l-2 border-l-teal';
      case 'slate':
      case 'charcoal':
      default:
        return 'border-l-2 border-l-border';
    }
  };

  return (
    <div
      className={`aml-panel rounded-md p-4 transition-colors hover:border-teal/60 ${getAccentBar()} ${className}`}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="font-mono text-[10px] uppercase tracking-wider text-text-secondary">
          {title}
        </span>
        {renderIcon()}
      </div>

      <div className="mt-2.5">
        {loading ? (
          <Skeleton className="h-8 w-24" />
        ) : (
          <div
            className={`font-mono font-medium tracking-tight text-text-primary tabular-nums ${
              large ? 'text-3xl' : 'text-xl'
            }`}
          >
            {value}
          </div>
        )}
      </div>

      {(displaySubtext || trend) && (
        <div className="mt-1.5 flex items-center gap-2 text-xs">
          {trend && (
            <span
              className={`font-mono text-[11px] font-medium tabular-nums ${
                trendDirection === 'up'
                  ? 'text-fraud'
                  : trendDirection === 'down'
                  ? 'text-teal'
                  : 'text-text-secondary'
              }`}
            >
              {trend}
            </span>
          )}
          {displaySubtext && (
            <span className="text-text-secondary text-[11px] font-sans truncate">
              {displaySubtext}
            </span>
          )}
        </div>
      )}
    </div>
  );
};
