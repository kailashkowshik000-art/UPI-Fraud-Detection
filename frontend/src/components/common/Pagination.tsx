import React from 'react';
import { ChevronLeft, ChevronRight } from 'lucide-react';
import { Button } from './Button';

export interface PaginationProps {
  currentPage: number;
  totalPages: number;
  totalItems?: number;
  pageSize?: number;
  onPageChange: (page: number) => void;
  className?: string;
}

export const Pagination: React.FC<PaginationProps> = ({
  currentPage,
  totalPages,
  totalItems,
  pageSize,
  onPageChange,
  className = '',
}) => {
  const safeTotalPages = Math.max(1, totalPages);
  const safePage = Math.min(Math.max(1, currentPage), safeTotalPages);
  const canPrev = safePage > 1;
  const canNext = safePage < safeTotalPages;

  const startItem =
    totalItems !== undefined && pageSize !== undefined && totalItems > 0
      ? (safePage - 1) * pageSize + 1
      : null;
  const endItem =
    startItem !== null && totalItems !== undefined && pageSize !== undefined
      ? Math.min(safePage * pageSize, totalItems)
      : null;

  return (
    <nav
      aria-label="Pagination"
      className={`flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between border-t border-[var(--color-border)] bg-[var(--color-sidebar)]/50 px-4 py-3 text-xs font-mono text-[var(--color-text-secondary)] ${className}`}
    >
      <div className="tabular-nums">
        {startItem !== null && endItem !== null && totalItems !== undefined ? (
          <span>
            Showing <strong className="text-[var(--color-text-primary)]">{startItem}–{endItem}</strong> of{' '}
            <strong className="text-[var(--color-text-primary)]">{totalItems}</strong>
          </span>
        ) : (
          <span>
            Page <strong className="text-[var(--color-text-primary)]">{safePage}</strong> of{' '}
            <strong className="text-[var(--color-text-primary)]">{safeTotalPages}</strong>
          </span>
        )}
      </div>

      <div className="flex items-center gap-2">
        <Button
          variant="outline"
          size="sm"
          disabled={!canPrev}
          onClick={() => onPageChange(safePage - 1)}
          aria-label="Previous page"
          leftIcon={<ChevronLeft className="h-3.5 w-3.5" />}
        >
          Previous
        </Button>

        <span
          aria-live="polite"
          className="px-2.5 py-1 rounded-sm border border-[var(--color-border)] bg-[var(--color-surface)] text-[11px] tabular-nums text-[var(--color-text-primary)]"
        >
          {safePage} / {safeTotalPages}
        </span>

        <Button
          variant="outline"
          size="sm"
          disabled={!canNext}
          onClick={() => onPageChange(safePage + 1)}
          aria-label="Next page"
          rightIcon={<ChevronRight className="h-3.5 w-3.5" />}
        >
          Next
        </Button>
      </div>
    </nav>
  );
};
