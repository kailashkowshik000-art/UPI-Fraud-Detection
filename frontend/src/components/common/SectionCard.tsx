import React from 'react';

export interface SectionCardProps {
  title?: string;
  description?: string;
  eyebrow?: string;
  actions?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
  bodyClassName?: string;
  noPadding?: boolean;
}

export const SectionCard: React.FC<SectionCardProps> = ({
  title,
  description,
  eyebrow,
  actions,
  children,
  className = '',
  bodyClassName = '',
  noPadding = false,
}) => {
  const hasHeader = Boolean(title || description || eyebrow || actions);

  return (
    <section className={`aml-panel overflow-hidden ${className}`}>
      {hasHeader && (
        <div className="flex flex-col gap-3 border-b border-[var(--color-border)] bg-[var(--color-surface-elevated)] px-5 py-4 sm:flex-row sm:items-center sm:justify-between">
          <div className="min-w-0">
            {eyebrow && (
              <span className="block font-mono text-[10px] font-medium uppercase tracking-widest text-[var(--color-teal)] mb-0.5">
                {eyebrow}
              </span>
            )}
            {title && (
              <h2 className="font-heading text-sm font-semibold text-[var(--color-text-primary)]">
                {title}
              </h2>
            )}
            {description && (
              <p className="mt-0.5 text-[11px] leading-relaxed text-[var(--color-text-secondary)]">
                {description}
              </p>
            )}
          </div>
          {actions && <div className="flex flex-wrap items-center gap-2 shrink-0">{actions}</div>}
        </div>
      )}

      <div className={`${noPadding ? '' : 'p-5'} ${bodyClassName}`}>{children}</div>
    </section>
  );
};
