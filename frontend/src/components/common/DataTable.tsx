import React from 'react';
import { EmptyState } from './EmptyState';
import { SkeletonTable } from './Skeleton';

export interface DataTableColumn<T> {
  key: string;
  header: string;
  align?: 'left' | 'right' | 'center';
  headerClassName?: string;
  cellClassName?: string;
  render: (row: T, index: number) => React.ReactNode;
}

export interface DataTableProps<T> {
  columns: DataTableColumn<T>[];
  data: T[];
  keyExtractor: (row: T, index: number) => string | number;
  loading?: boolean;
  skeletonRows?: number;
  emptyTitle?: string;
  emptyMessage?: string;
  emptyActionText?: string;
  onEmptyAction?: () => void;
  onRowClick?: (row: T) => void;
  caption?: string;
  className?: string;
}

export function DataTable<T>({
  columns,
  data,
  keyExtractor,
  loading = false,
  skeletonRows = 5,
  emptyTitle = 'No Records Available',
  emptyMessage = 'No records match your current query or filter selection.',
  emptyActionText,
  onEmptyAction,
  onRowClick,
  caption,
  className = '',
}: DataTableProps<T>) {
  if (loading && data.length === 0) {
    return (
      <SkeletonTable
        rows={skeletonRows}
        columns={Math.max(columns.length, 3)}
        className={className}
      />
    );
  }

  if (!loading && data.length === 0) {
    return (
      <EmptyState
        title={emptyTitle}
        message={emptyMessage}
        actionText={emptyActionText}
        onAction={onEmptyAction}
        className={className}
      />
    );
  }

  const alignClass = (align?: 'left' | 'right' | 'center') => {
    if (align === 'right') return 'text-right';
    if (align === 'center') return 'text-center';
    return 'text-left';
  };

  return (
    <div className={`aml-panel overflow-hidden ${className}`}>
      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-xs">
          {caption && <caption className="sr-only">{caption}</caption>}
          <thead>
            <tr className="aml-table-head">
              {columns.map((col) => (
                <th
                  key={col.key}
                  scope="col"
                  className={`px-4 py-3 font-semibold ${alignClass(col.align)} ${col.headerClassName || ''}`}
                >
                  {col.header}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-[var(--color-border-subtle)]">
            {data.map((row, rowIdx) => {
              const interactive = Boolean(onRowClick);
              return (
                <tr
                  key={keyExtractor(row, rowIdx)}
                  onClick={interactive ? () => onRowClick?.(row) : undefined}
                  onKeyDown={
                    interactive
                      ? (e) => {
                          if (e.key === 'Enter' || e.key === ' ') {
                            e.preventDefault();
                            onRowClick?.(row);
                          }
                        }
                      : undefined
                  }
                  tabIndex={interactive ? 0 : undefined}
                  className={`aml-table-row ${
                    interactive
                      ? 'cursor-pointer focus-visible:outline-none focus-visible:bg-[var(--color-surface-elevated)]'
                      : ''
                  }`}
                >
                  {columns.map((col) => (
                    <td
                      key={col.key}
                      className={`px-4 py-3 text-[var(--color-text-primary)] ${alignClass(col.align)} ${col.cellClassName || ''}`}
                    >
                      {col.render(row, rowIdx)}
                    </td>
                  ))}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
