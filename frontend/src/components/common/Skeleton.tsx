import React from 'react';

export interface SkeletonProps {
  className?: string;
}

export const Skeleton: React.FC<SkeletonProps> = ({ className = '' }) => (
  <div
    aria-hidden="true"
    className={`animate-pulse rounded-sm bg-[var(--color-surface-elevated)] ${className}`}
  />
);

export const SkeletonText: React.FC<{ lines?: number; className?: string }> = ({
  lines = 3,
  className = '',
}) => (
  <div className={`space-y-2 ${className}`} aria-hidden="true">
    {Array.from({ length: lines }).map((_, idx) => (
      <Skeleton
        key={idx}
        className={`h-3 ${idx === lines - 1 && lines > 1 ? 'w-3/4' : 'w-full'}`}
      />
    ))}
  </div>
);

export const SkeletonMetricCard: React.FC<{ className?: string }> = ({ className = '' }) => (
  <div
    aria-hidden="true"
    className={`rounded-md border border-[var(--color-border)] border-l-2 border-l-[var(--color-border)] bg-[var(--color-surface)] p-4 ${className}`}
  >
    <div className="flex items-center justify-between">
      <Skeleton className="h-3 w-24" />
      <Skeleton className="h-4 w-4" />
    </div>
    <Skeleton className="mt-3 h-7 w-20" />
    <Skeleton className="mt-2.5 h-3 w-32" />
  </div>
);

export const SkeletonCard: React.FC<{ className?: string; lines?: number }> = ({
  className = '',
  lines = 4,
}) => (
  <div
    aria-hidden="true"
    className={`aml-panel p-5 space-y-4 ${className}`}
  >
    <div className="flex items-center justify-between border-b border-[var(--color-border-subtle)] pb-3">
      <div className="space-y-1.5">
        <Skeleton className="h-3 w-28" />
        <Skeleton className="h-4 w-44" />
      </div>
      <Skeleton className="h-8 w-24" />
    </div>
    <SkeletonText lines={lines} />
  </div>
);

export const SkeletonTable: React.FC<{
  rows?: number;
  columns?: number;
  className?: string;
}> = ({ rows = 5, columns = 5, className = '' }) => (
  <div
    aria-hidden="true"
    className={`aml-panel overflow-hidden ${className}`}
  >
    <div className="border-b border-[var(--color-border)] bg-[var(--color-sidebar)] px-4 py-3 grid gap-4"
         style={{ gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))` }}>
      {Array.from({ length: columns }).map((_, cIdx) => (
        <Skeleton key={cIdx} className="h-3 w-20" />
      ))}
    </div>
    <div className="divide-y divide-[var(--color-border-subtle)]">
      {Array.from({ length: rows }).map((_, rIdx) => (
        <div
          key={rIdx}
          className="px-4 py-3.5 grid gap-4 items-center"
          style={{ gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))` }}
        >
          {Array.from({ length: columns }).map((_, cIdx) => (
            <Skeleton key={cIdx} className={`h-3.5 ${cIdx === 0 ? 'w-3/4' : 'w-full'}`} />
          ))}
        </div>
      ))}
    </div>
  </div>
);

export const SkeletonChart: React.FC<{ heightClass?: string; className?: string }> = ({
  heightClass = 'h-64',
  className = '',
}) => (
  <div aria-hidden="true" className={`aml-panel p-5 space-y-4 ${className}`}>
    <div className="flex items-center justify-between">
      <Skeleton className="h-4 w-40" />
      <Skeleton className="h-6 w-20" />
    </div>
    <div className={`w-full rounded-sm border border-[var(--color-border-subtle)] bg-[var(--color-sidebar)]/60 p-4 flex items-end gap-3 ${heightClass}`}>
      <Skeleton className="h-1/3 flex-1" />
      <Skeleton className="h-2/3 flex-1" />
      <Skeleton className="h-1/2 flex-1" />
      <Skeleton className="h-4/5 flex-1" />
      <Skeleton className="h-2/5 flex-1" />
      <Skeleton className="h-3/4 flex-1" />
    </div>
  </div>
);
