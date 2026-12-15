import React, { useMemo } from 'react';
import { GraphNode, GraphEdge, EdgeStatus } from '../../utils/networkGraphBuilder';

interface TransactionNetwork2DFallbackProps {
  nodes: GraphNode[];
  edges: GraphEdge[];
  selectedNodeId: string | null;
  selectedEdgeId?: string | null;
  onSelectNode: (nodeId: string | null) => void;
  onSelectEdge?: (edgeId: string | null) => void;
  zoomScale?: number;
  reason?: string;
}

const EDGE_HEX: Record<EdgeStatus, string> = {
  FRAUD: '#EF5350',
  HIGH_RISK: '#F97316',
  MEDIUM_RISK: '#F0A44B',
  GENUINE: '#22B8CF',
  UNSCORED: '#64748B',
};

function nodeColor(node: GraphNode): string {
  switch (node.entityClassification) {
    case 'HIGH_RISK':
      return '#EF5350';
    case 'FRAUD_ASSOCIATED':
      return '#F97316';
    case 'RISK_ASSOCIATED':
      return '#F0A44B';
    case 'UNSCORED':
      return '#64748B';
    case 'GENUINE':
    default:
      return node.role === 'MERCHANT' || node.role === 'RECEIVER' ? '#22B8CF' : '#00BFA5';
  }
}

export const TransactionNetwork2DFallback: React.FC<TransactionNetwork2DFallbackProps> = ({
  nodes,
  edges,
  selectedNodeId,
  selectedEdgeId = null,
  onSelectNode,
  onSelectEdge,
  zoomScale = 1,
  reason,
}) => {
  const projected = useMemo(() => {
    const map = new Map<string, { x: number; y: number }>();
    nodes.forEach((n) => {
      const x = 360 + n.position[0] * 34;
      const y = 200 + n.position[2] * 17 - n.position[1] * 8;
      map.set(n.id, {
        x: Math.max(48, Math.min(672, x)),
        y: Math.max(36, Math.min(364, y)),
      });
    });
    return map;
  }, [nodes]);

  const activeEdge = useMemo(
    () => (selectedEdgeId ? edges.find((e) => e.id === selectedEdgeId) || null : null),
    [selectedEdgeId, edges]
  );

  const connectedSet = useMemo(() => {
    if (selectedNodeId) {
      const set = new Set<string>([selectedNodeId]);
      edges.forEach((e) => {
        if (e.source === selectedNodeId) set.add(e.target);
        if (e.target === selectedNodeId) set.add(e.source);
      });
      return set;
    }
    if (activeEdge) {
      return new Set<string>([activeEdge.source, activeEdge.target]);
    }
    return null;
  }, [selectedNodeId, activeEdge, edges]);

  const viewBox = useMemo(() => {
    const safeZoom = Math.max(0.7, Math.min(2.2, zoomScale));
    const width = 720 / safeZoom;
    const height = 400 / safeZoom;
    const selPt = selectedNodeId ? projected.get(selectedNodeId) : undefined;
    const cx = selPt ? selPt.x : 360;
    const cy = selPt ? selPt.y : 200;
    const x = Math.max(0, Math.min(720 - width, cx - width / 2));
    const y = Math.max(0, Math.min(400 - height, cy - height / 2));
    return `${x.toFixed(1)} ${y.toFixed(1)} ${width.toFixed(1)} ${height.toFixed(1)}`;
  }, [zoomScale, selectedNodeId, projected]);

  return (
    <div className="relative h-full w-full bg-[#071321] flex flex-col">
      {reason && (
        <div className="pointer-events-none absolute bottom-3 right-3 z-10 px-2.5 py-1 rounded-sm bg-[#142B40]/95 border border-[#243C52] text-[10px] font-mono text-[#22B8CF]">
          2D Vector Mode: {reason}
        </div>
      )}
      <svg
        viewBox={viewBox}
        className="w-full h-full flex-1 select-none"
        role="img"
        aria-label="2D Interactive UPI Transaction Network Fallback"
        onClick={() => {
          onSelectNode(null);
          onSelectEdge?.(null);
        }}
      >
        <defs>
          <marker id="arrow-genuine" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#22B8CF" />
          </marker>
          <marker id="arrow-medium" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#F0A44B" />
          </marker>
          <marker id="arrow-high" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#F97316" />
          </marker>
          <marker id="arrow-fraud" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#EF5350" />
          </marker>
          <marker id="arrow-unscored" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748B" />
          </marker>
        </defs>

        {/* Coordinate grid */}
        <g stroke="#142B40" strokeWidth="1">
          {[80, 160, 240, 320].map((y) => (
            <line key={`h-${y}`} x1="0" y1={y} x2="720" y2={y} />
          ))}
          {[120, 240, 360, 480, 600].map((x) => (
            <line key={`v-${x}`} x1={x} y1="0" x2={x} y2="400" />
          ))}
        </g>

        {/* Directed Edges colored strictly by transaction-level edgeStatus */}
        {edges.map((e) => {
          const s = projected.get(e.source);
          const t = projected.get(e.target);
          if (!s || !t) return null;
          const edgeSelected = selectedEdgeId === e.id;
          const isHighlighted = selectedNodeId
            ? e.source === selectedNodeId || e.target === selectedNodeId
            : edgeSelected;
          const isDimmed = selectedNodeId
            ? !isHighlighted
            : Boolean(selectedEdgeId && selectedEdgeId !== e.id);
          const strokeColor = edgeSelected ? '#EAF0F5' : EDGE_HEX[e.edgeStatus];
          const markerId =
            e.edgeStatus === 'FRAUD'
              ? 'url(#arrow-fraud)'
              : e.edgeStatus === 'HIGH_RISK'
              ? 'url(#arrow-high)'
              : e.edgeStatus === 'MEDIUM_RISK'
              ? 'url(#arrow-medium)'
              : e.edgeStatus === 'UNSCORED'
              ? 'url(#arrow-unscored)'
              : 'url(#arrow-genuine)';

          // Fan out parallel edges cleanly using quadratic Bezier curve
          const dx = t.x - s.x;
          const dy = t.y - s.y;
          const len = Math.max(Math.hypot(dx, dy), 1);
          const nx = -dy / len;
          const ny = dx / len;
          const spread = Math.max(-4, Math.min(4, e.parallelIndex - (e.parallelCount - 1) / 2));
          const cx = (s.x + t.x) / 2 + nx * spread * 14;
          const cy = (s.y + t.y) / 2 + ny * spread * 14;
          const d = `M ${s.x} ${s.y} Q ${cx} ${cy} ${t.x} ${t.y}`;

          return (
            <g
              key={e.id}
              className={onSelectEdge ? 'cursor-pointer' : undefined}
              onClick={(ev) => {
                if (!onSelectEdge) return;
                ev.stopPropagation();
                onSelectEdge(selectedEdgeId === e.id ? null : e.id);
              }}
            >
              <path
                d={d}
                fill="none"
                stroke={strokeColor}
                strokeDasharray={e.edgeStatus === 'UNSCORED' ? '4 3' : undefined}
                strokeWidth={edgeSelected ? 3.2 : isHighlighted ? 2.2 : e.edgeStatus === 'FRAUD' ? 1.7 : 1.15}
                strokeOpacity={isDimmed ? 0.14 : edgeSelected || isHighlighted ? 0.98 : 0.65}
                markerEnd={markerId}
              />
              {onSelectEdge && (
                <path d={d} fill="none" stroke="transparent" strokeWidth={12} />
              )}
            </g>
          );
        })}

        {/* Nodes colored strictly by entityClassification */}
        {nodes.map((node) => {
          const pt = projected.get(node.id);
          if (!pt) return null;
          const fill = nodeColor(node);
          const isSelected = selectedNodeId === node.id;
          const isNeighbor = connectedSet ? connectedSet.has(node.id) : false;
          const isDimmed = connectedSet ? !isNeighbor : false;
          const isElevated =
            node.entityClassification === 'HIGH_RISK' || node.entityClassification === 'FRAUD_ASSOCIATED';
          const radius = isSelected ? 12 : isElevated ? 10 : 8;

          return (
            <g
              key={node.id}
              transform={`translate(${pt.x}, ${pt.y})`}
              className="cursor-pointer"
              opacity={isDimmed ? 0.22 : 1}
              onClick={(ev) => {
                ev.stopPropagation();
                onSelectNode(selectedNodeId === node.id ? null : node.id);
              }}
            >
              {(isSelected || isElevated) && (
                <circle r={radius + 5} fill="none" stroke={isSelected ? '#EAF0F5' : fill} strokeWidth="1.2" strokeOpacity="0.65" />
              )}
              {node.role === 'MERCHANT' ? (
                <rect
                  x={-radius}
                  y={-radius}
                  width={radius * 2}
                  height={radius * 2}
                  rx={2}
                  fill={fill}
                  stroke="#071321"
                  strokeWidth="1.5"
                />
              ) : (
                <circle r={radius} fill={fill} stroke="#071321" strokeWidth="1.5" />
              )}
              <text
                y={radius + 13}
                textAnchor="middle"
                fill="#EAF0F5"
                fontSize="9.5"
                fontFamily="JetBrains Mono, monospace"
              >
                {node.label.length > 22 ? `${node.label.slice(0, 20)}…` : node.label}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
};
