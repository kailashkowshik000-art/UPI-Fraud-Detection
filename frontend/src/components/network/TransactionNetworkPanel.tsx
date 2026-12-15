import React from 'react';
import { Maximize2 } from 'lucide-react';
import { useNavigate } from 'react-router-dom';
import type { PredictionResponseItem, TransactionResponseItem } from '../../types/api';
import type { GraphEdge, GraphNode } from '../../utils/networkGraphBuilder';
import {
  type ExternalGraphSelection,
  TransactionNetworkContainer,
} from './TransactionNetworkContainer';

export interface TransactionNetworkPanelProps {
  transactions: TransactionResponseItem[];
  predictions: PredictionResponseItem[];
  loading?: boolean;
  error?: string | null;
  onRetry?: () => void;
  heightClass?: string;
  showFullViewAction?: boolean;
  workspaceMode?: boolean;
  externalSelection?: ExternalGraphSelection | null;
  onFilteredDataChange?: (edges: GraphEdge[], nodes: GraphNode[], isSynthetic: boolean) => void;
  id?: string;
  className?: string;
}

/**
 * Shared 3D UPI Transaction Network panel reused by Dashboard and the dedicated
 * Transaction Network view so both consume identical graph state, controls,
 * node/edge classification rules, 2D fallback, loading skeleton, empty, and error states.
 */
export const TransactionNetworkPanel: React.FC<TransactionNetworkPanelProps> = ({
  transactions,
  predictions,
  loading = false,
  error = null,
  onRetry,
  heightClass = 'h-[420px] sm:h-[540px] lg:h-[580px]',
  showFullViewAction = false,
  workspaceMode = false,
  externalSelection = null,
  onFilteredDataChange,
  id,
  className = '',
}) => {
  const navigate = useNavigate();

  const fullViewAction = showFullViewAction ? (
    <button
      type="button"
      onClick={() => navigate('/network')}
      className="inline-flex items-center gap-1 px-2.5 py-1 rounded-sm border border-[#243C52] bg-[#142B40] text-[10px] font-mono text-[#EAF0F5] hover:border-[#22B8CF] hover:text-[#22B8CF] transition"
      aria-label="Open full-page Transaction Network view"
    >
      <Maximize2 className="w-3 h-3" aria-hidden="true" />
      Full View
    </button>
  ) : undefined;

  return (
    <section
      id={id}
      aria-label="3D UPI Transaction Network"
      className={`scroll-mt-28 ${className}`}
    >
      <TransactionNetworkContainer
        transactions={transactions}
        predictions={predictions}
        loading={loading}
        error={error}
        onRetry={onRetry}
        heightClass={heightClass}
        headerAction={fullViewAction}
        workspaceMode={workspaceMode}
        externalSelection={externalSelection}
        onFilteredDataChange={onFilteredDataChange}
      />
    </section>
  );
};
