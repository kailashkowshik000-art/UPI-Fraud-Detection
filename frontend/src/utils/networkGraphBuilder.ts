/**
 * utils/networkGraphBuilder.ts — Audited UPI Transaction Graph Derivation & Layout Engine
 * =======================================================================================
 * Strictly enforces transaction-level edge classification and entity-level risk aggregation:
 *   - Edge statuses: 'GENUINE' | 'MEDIUM_RISK' | 'HIGH_RISK' | 'FRAUD' | 'UNSCORED'
 *   - Entity classifications: 'GENUINE' | 'RISK_ASSOCIATED' | 'FRAUD_ASSOCIATED' | 'HIGH_RISK' | 'UNSCORED'
 *
 * Key Integrity Guarantees:
 *   1. Missing predictions NEVER default to GENUINE or FRAUD; they are marked 'UNSCORED'.
 *   2. Duplicate predictions for the same transaction_id are deduplicated deterministically
 *      (latest by prediction_timestamp, then id), preventing double-counting.
 *   3. Orphan predictions (without a matching transaction record) never fabricate graph edges
 *      and are reported via unmatchedPredictionCount.
 *   4. Entity-level fraud association NEVER propagates fraud status onto genuine connected edges
 *      or onto innocent counterparty entities.
 */

import type { TransactionResponseItem, PredictionResponseItem } from '../types/api';

export type NodeRole = 'SENDER' | 'RECEIVER' | 'MERCHANT' | 'BANK_HUB' | 'MULE_SUSPECT';

export type EdgeStatus = 'GENUINE' | 'MEDIUM_RISK' | 'HIGH_RISK' | 'FRAUD' | 'UNSCORED';

export type EntityClassification =
  | 'GENUINE'
  | 'RISK_ASSOCIATED'
  | 'FRAUD_ASSOCIATED'
  | 'HIGH_RISK'
  | 'UNSCORED';

export interface GraphNode {
  id: string;
  label: string;
  role: NodeRole;
  bank?: string | null;
  entityClassification: EntityClassification;
  classificationReason: string;
  maxProbability: number;
  genuineCount: number;
  mediumRiskCount: number;
  highRiskNonFraudCount: number;
  fraudCount: number;
  unscoredCount: number;
  scoredCount: number;
  fraudRatePct: number;
  totalVolume: number;
  fraudVolume: number;
  txCount: number;
  isDerivedFromBankFallback: boolean;
  position: [number, number, number];
}

export interface GraphEdge {
  id: string;
  transactionId: string;
  source: string;
  target: string;
  amount: number;
  channel: string;
  transactionType: string;
  timestamp: string;
  edgeStatus: EdgeStatus;
  transactionStatus?: string;
  rawRiskLevel: string | null;
  calibratedProbability: number | null;
  predictedClass: number | null;
  modelName?: string;
  modelConfiguration?: string;
  predictionCount: number;
  parallelIndex: number;
  parallelCount: number;
}

export interface NetworkSummaryMetrics {
  totalEntities: number;
  totalEdges: number;
  genuineEdges: number;
  mediumRiskEdges: number;
  highRiskEdges: number;
  fraudEdges: number;
  unscoredEdges: number;
  fraudPrevalencePct: number;
  genuineEntities: number;
  suspiciousEntities: number; // RISK_ASSOCIATED + FRAUD_ASSOCIATED + HIGH_RISK
  riskAssociatedEntities: number;
  fraudAssociatedEntities: number;
  highRiskEntities: number;
  unscoredEntities: number;
  unmatchedPredictionCount: number;
  duplicatePredictionTransactions: number;
  missingEndpointEdgeCount: number;
}

export interface NetworkGraphData {
  nodes: GraphNode[];
  edges: GraphEdge[];
  summary: NetworkSummaryMetrics;
  isSyntheticSample: boolean;
  totalTransactionsEvaluated: number;
  truncatedForPerformance: boolean;
  dataSourceNote: string;
}

const MAX_NODES = 60;
const MAX_EDGES = 120;

/**
 * Classifies a single transaction edge strictly from its own prediction record.
 */
export function classifyEdgeStatus(pred?: PredictionResponseItem | null): EdgeStatus {
  if (!pred) return 'UNSCORED';
  if (pred.predicted_class === 1) return 'FRAUD';
  const lvl = (pred.risk_level || '').toUpperCase();
  if (lvl === 'HIGH' || lvl === 'CRITICAL') return 'HIGH_RISK';
  if (lvl === 'MEDIUM') return 'MEDIUM_RISK';
  return 'GENUINE';
}

/**
 * Deterministically picks the latest prediction for each transaction_id
 * and counts duplicates and unmatched orphan predictions.
 */
function indexPredictions(
  transactions: TransactionResponseItem[],
  predictions: PredictionResponseItem[]
) {
  const validTxnIds = new Set(transactions.map((t) => t.transaction_id));
  const countsByTxn = new Map<string, number>();
  const latestByTxn = new Map<string, PredictionResponseItem>();
  let unmatchedPredictionCount = 0;

  // Sort predictions newest-first deterministically by timestamp, then id
  const sortedPreds = [...predictions].sort((a, b) => {
    const tA = new Date(a.prediction_timestamp || 0).getTime();
    const tB = new Date(b.prediction_timestamp || 0).getTime();
    if (tB !== tA) return tB - tA;
    return (b.id || 0) - (a.id || 0);
  });

  for (const p of sortedPreds) {
    if (!validTxnIds.has(p.transaction_id)) {
      unmatchedPredictionCount += 1;
      continue;
    }
    countsByTxn.set(p.transaction_id, (countsByTxn.get(p.transaction_id) || 0) + 1);
    if (!latestByTxn.has(p.transaction_id)) {
      latestByTxn.set(p.transaction_id, p);
    }
  }

  let duplicatePredictionTransactions = 0;
  countsByTxn.forEach((cnt) => {
    if (cnt > 1) duplicatePredictionTransactions += 1;
  });

  return {
    latestByTxn,
    countsByTxn,
    unmatchedPredictionCount,
    duplicatePredictionTransactions,
  };
}

/**
 * Documented Entity Risk Aggregation Rule:
 *   - UNSCORED:          scoredCount === 0 && unscoredCount > 0
 *   - HIGH_RISK:         (fraudCount >= 2 && fraudRatePct >= 50)
 *                        OR (fraudCount >= 1 && fraudCount === scoredCount && fraudVolume >= 50000)
 *                        OR (highRiskNonFraudCount >= 2)
 *   - FRAUD_ASSOCIATED:  fraudCount >= 1 (does not meet HIGH_RISK escalation criteria)
 *   - RISK_ASSOCIATED:   fraudCount === 0 && (mediumRiskCount >= 1 || highRiskNonFraudCount >= 1)
 *   - GENUINE:           scoredCount >= 1 && fraudCount === 0 && mediumRiskCount === 0 && highRiskNonFraudCount === 0
 */
export function classifyEntityFromCounts(stats: {
  genuineCount: number;
  mediumRiskCount: number;
  highRiskNonFraudCount: number;
  fraudCount: number;
  unscoredCount: number;
  fraudVolume: number;
}): { classification: EntityClassification; reason: string; fraudRatePct: number } {
  const scoredCount =
    stats.genuineCount + stats.mediumRiskCount + stats.highRiskNonFraudCount + stats.fraudCount;
  const fraudRatePct = scoredCount > 0 ? (stats.fraudCount / scoredCount) * 100 : 0;

  if (scoredCount === 0) {
    return {
      classification: 'UNSCORED',
      reason: `All ${stats.unscoredCount} connected transaction(s) lack persisted model predictions.`,
      fraudRatePct: 0,
    };
  }

  const meetsConcentrationRule = stats.fraudCount >= 2 && fraudRatePct >= 50;
  const meetsPureHighValueRule =
    stats.fraudCount >= 1 && stats.fraudCount === scoredCount && stats.fraudVolume >= 50000;
  const meetsHighRiskEscalation = stats.highRiskNonFraudCount >= 2;

  if (meetsConcentrationRule || meetsPureHighValueRule || meetsHighRiskEscalation) {
    const reason = meetsConcentrationRule
      ? `High-Risk Rule: ${stats.fraudCount}/${scoredCount} (${fraudRatePct.toFixed(1)}%) scored txns classified FRAUD (>= 2 & >= 50%).`
      : meetsPureHighValueRule
      ? `High-Risk Rule: 100% fraud exposure (${stats.fraudCount} txn, ₹${stats.fraudVolume.toLocaleString()} >= ₹50,000).`
      : `High-Risk Rule: ${stats.highRiskNonFraudCount} HIGH-risk transactions connected.`;
    return { classification: 'HIGH_RISK', reason, fraudRatePct };
  }

  if (stats.fraudCount >= 1) {
    return {
      classification: 'FRAUD_ASSOCIATED',
      reason: `Connected to ${stats.fraudCount} fraud-predicted txn(s) alongside ${stats.genuineCount} genuine txn(s) (${fraudRatePct.toFixed(1)}% fraud share).`,
      fraudRatePct,
    };
  }

  if (stats.mediumRiskCount >= 1 || stats.highRiskNonFraudCount >= 1) {
    return {
      classification: 'RISK_ASSOCIATED',
      reason: `Zero fraud predictions; connected to ${stats.mediumRiskCount + stats.highRiskNonFraudCount} elevated-risk txn(s).`,
      fraudRatePct: 0,
    };
  }

  return {
    classification: 'GENUINE',
    reason: `All ${scoredCount} scored transaction(s) cleared as GENUINE (0 fraud/suspicious links).`,
    fraudRatePct: 0,
  };
}

/**
 * Computes summary metrics strictly from the supplied nodes and edges.
 */
export function computeNetworkSummary(
  nodes: GraphNode[],
  edges: GraphEdge[],
  auditMeta: {
    unmatchedPredictionCount?: number;
    duplicatePredictionTransactions?: number;
    missingEndpointEdgeCount?: number;
  } = {}
): NetworkSummaryMetrics {
  let genuineEdges = 0;
  let mediumRiskEdges = 0;
  let highRiskEdges = 0;
  let fraudEdges = 0;
  let unscoredEdges = 0;

  for (const e of edges) {
    if (e.edgeStatus === 'FRAUD') fraudEdges += 1;
    else if (e.edgeStatus === 'HIGH_RISK') highRiskEdges += 1;
    else if (e.edgeStatus === 'MEDIUM_RISK') mediumRiskEdges += 1;
    else if (e.edgeStatus === 'UNSCORED') unscoredEdges += 1;
    else genuineEdges += 1;
  }

  let genuineEntities = 0;
  let riskAssociatedEntities = 0;
  let fraudAssociatedEntities = 0;
  let highRiskEntities = 0;
  let unscoredEntities = 0;

  for (const n of nodes) {
    if (n.entityClassification === 'HIGH_RISK') highRiskEntities += 1;
    else if (n.entityClassification === 'FRAUD_ASSOCIATED') fraudAssociatedEntities += 1;
    else if (n.entityClassification === 'RISK_ASSOCIATED') riskAssociatedEntities += 1;
    else if (n.entityClassification === 'UNSCORED') unscoredEntities += 1;
    else genuineEntities += 1;
  }

  const totalEdges = edges.length;
  const fraudPrevalencePct = totalEdges > 0 ? (fraudEdges / totalEdges) * 100 : 0;

  return {
    totalEntities: nodes.length,
    totalEdges,
    genuineEdges,
    mediumRiskEdges,
    highRiskEdges,
    fraudEdges,
    unscoredEdges,
    fraudPrevalencePct,
    genuineEntities,
    suspiciousEntities: riskAssociatedEntities + fraudAssociatedEntities + highRiskEntities,
    riskAssociatedEntities,
    fraudAssociatedEntities,
    highRiskEntities,
    unscoredEntities,
    unmatchedPredictionCount: auditMeta.unmatchedPredictionCount || 0,
    duplicatePredictionTransactions: auditMeta.duplicatePredictionTransactions || 0,
    missingEndpointEdgeCount: auditMeta.missingEndpointEdgeCount || 0,
  };
}

/**
 * Deterministic 3D force relaxation layout (< 2ms for <= 60 nodes).
 */
function computeDeterministic3DLayout(
  nodes: Omit<GraphNode, 'position'>[],
  edges: GraphEdge[]
): GraphNode[] {
  const n = nodes.length;
  if (n === 0) return [];

  const pos: [number, number, number][] = nodes.map((node, i) => {
    const angle = (i / Math.max(n, 1)) * Math.PI * 2;
    const radius =
      node.entityClassification === 'HIGH_RISK' || node.entityClassification === 'FRAUD_ASSOCIATED'
        ? 3.4
        : 5.4 + (i % 3) * 1.0;
    const yOffset =
      node.role === 'SENDER'
        ? 1.0
        : node.role === 'MERCHANT'
        ? -1.2
        : node.role === 'MULE_SUSPECT'
        ? 0.2
        : -0.5;
    return [
      Math.cos(angle) * radius,
      yOffset + Math.sin(i * 1.7) * 0.8,
      Math.sin(angle) * radius,
    ];
  });

  const idxMap = new Map<string, number>();
  nodes.forEach((node, i) => idxMap.set(node.id, i));

  const iterations = 45;
  const repulsion = 4.5;
  const springK = 0.045;
  const idealLen = 3.6;

  for (let iter = 0; iter < iterations; iter++) {
    const forces: [number, number, number][] = Array.from({ length: n }, () => [0, 0, 0]);

    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const dx = pos[i][0] - pos[j][0];
        const dy = pos[i][1] - pos[j][1];
        const dz = pos[i][2] - pos[j][2];
        const distSq = Math.max(dx * dx + dy * dy + dz * dz, 0.25);
        const dist = Math.sqrt(distSq);
        const f = repulsion / distSq;
        const fx = (dx / dist) * f;
        const fy = (dy / dist) * f;
        const fz = (dz / dist) * f;
        forces[i][0] += fx;
        forces[i][1] += fy;
        forces[i][2] += fz;
        forces[j][0] -= fx;
        forces[j][1] -= fy;
        forces[j][2] -= fz;
      }
    }

    for (const e of edges) {
      const si = idxMap.get(e.source);
      const ti = idxMap.get(e.target);
      if (si === undefined || ti === undefined || si === ti) continue;
      const dx = pos[ti][0] - pos[si][0];
      const dy = pos[ti][1] - pos[si][1];
      const dz = pos[ti][2] - pos[si][2];
      const dist = Math.max(Math.sqrt(dx * dx + dy * dy + dz * dz), 0.1);
      const f = (dist - idealLen) * springK;
      const fx = (dx / dist) * f;
      const fy = (dy / dist) * f;
      const fz = (dz / dist) * f;
      forces[si][0] += fx;
      forces[si][1] += fy;
      forces[si][2] += fz;
      forces[ti][0] -= fx;
      forces[ti][1] -= fy;
      forces[ti][2] -= fz;
    }

    for (let i = 0; i < n; i++) {
      forces[i][0] -= pos[i][0] * 0.03;
      forces[i][1] -= pos[i][1] * 0.05;
      forces[i][2] -= pos[i][2] * 0.03;
      pos[i][0] = Math.max(-9, Math.min(9, pos[i][0] + forces[i][0] * 0.25));
      pos[i][1] = Math.max(-4.2, Math.min(4.2, pos[i][1] + forces[i][1] * 0.25));
      pos[i][2] = Math.max(-9, Math.min(9, pos[i][2] + forces[i][2] * 0.25));
    }
  }

  return nodes.map((node, i) => ({
    ...node,
    position: pos[i],
  }));
}

/**
 * Assigns parallelIndex and parallelCount per directed (source, target) corridor
 * so multiple transactions between the same two accounts fan out cleanly in 3D/2D.
 */
function annotateParallelEdges(edges: GraphEdge[]): GraphEdge[] {
  const groups = new Map<string, GraphEdge[]>();
  for (const e of edges) {
    const key = `${e.source}->${e.target}`;
    const arr = groups.get(key) || [];
    arr.push(e);
    groups.set(key, arr);
  }
  groups.forEach((arr) => {
    const count = arr.length;
    arr.forEach((e, idx) => {
      e.parallelIndex = idx;
      e.parallelCount = count;
    });
  });
  return edges;
}

/**
 * Derives an audited UPI transaction network strictly from live PostgreSQL records.
 */
export function buildLiveNetworkGraph(
  transactions: TransactionResponseItem[],
  predictions: PredictionResponseItem[]
): NetworkGraphData {
  const {
    latestByTxn,
    countsByTxn,
    unmatchedPredictionCount,
    duplicatePredictionTransactions,
  } = indexPredictions(transactions, predictions);

  type MutableNodeAcc = Omit<
    GraphNode,
    'position' | 'entityClassification' | 'classificationReason' | 'scoredCount' | 'fraudRatePct'
  >;

  const nodeMap = new Map<string, MutableNodeAcc>();
  const rawEdges: GraphEdge[] = [];
  let truncated = false;
  let missingEndpointEdgeCount = 0;

  // Prefer explicit sender/receiver records first, then newest id descending
  const sortedTxns = [...transactions].sort((a, b) => {
    const aHasIds = a.sender_id && a.receiver_id ? 1 : 0;
    const bHasIds = b.sender_id && b.receiver_id ? 1 : 0;
    if (aHasIds !== bHasIds) return bHasIds - aHasIds;
    return b.id - a.id;
  });

  const accumulateNode = (
    key: string,
    label: string,
    role: NodeRole,
    bank: string | null | undefined,
    isFallback: boolean,
    edgeStatus: EdgeStatus,
    prob: number,
    amount: number
  ) => {
    if (!nodeMap.has(key)) {
      nodeMap.set(key, {
        id: key,
        label,
        role,
        bank: bank || null,
        maxProbability: prob,
        genuineCount: edgeStatus === 'GENUINE' ? 1 : 0,
        mediumRiskCount: edgeStatus === 'MEDIUM_RISK' ? 1 : 0,
        highRiskNonFraudCount: edgeStatus === 'HIGH_RISK' ? 1 : 0,
        fraudCount: edgeStatus === 'FRAUD' ? 1 : 0,
        unscoredCount: edgeStatus === 'UNSCORED' ? 1 : 0,
        totalVolume: amount,
        fraudVolume: edgeStatus === 'FRAUD' ? amount : 0,
        txCount: 1,
        isDerivedFromBankFallback: isFallback,
      });
    } else {
      const node = nodeMap.get(key)!;
      node.maxProbability = Math.max(node.maxProbability, prob);
      if (edgeStatus === 'GENUINE') node.genuineCount += 1;
      else if (edgeStatus === 'MEDIUM_RISK') node.mediumRiskCount += 1;
      else if (edgeStatus === 'HIGH_RISK') node.highRiskNonFraudCount += 1;
      else if (edgeStatus === 'FRAUD') {
        node.fraudCount += 1;
        node.fraudVolume += amount;
      } else {
        node.unscoredCount += 1;
      }
      node.totalVolume += amount;
      node.txCount += 1;
    }
  };

  for (const txn of sortedTxns) {
    if (rawEdges.length >= MAX_EDGES) {
      truncated = true;
      break;
    }

    const pred = latestByTxn.get(txn.transaction_id);
    const edgeStatus = classifyEdgeStatus(pred);
    const prob = pred ? pred.calibrated_probability : 0;

    const hasSenderId = Boolean(txn.sender_id && txn.sender_id.trim());
    const hasReceiverId = Boolean(txn.receiver_id && txn.receiver_id.trim());

    if (!hasSenderId || !hasReceiverId) {
      missingEndpointEdgeCount += 1;
    }

    const srcKey = hasSenderId
      ? `S:${txn.sender_id!.trim()}`
      : `UNSPEC_SRC:${txn.sender_bank || 'UNKNOWN'}`;
    const dstKey = hasReceiverId
      ? `R:${txn.receiver_id!.trim()}`
      : `UNSPEC_DST:${txn.receiver_bank || 'UNKNOWN'}`;

    const srcLabel = hasSenderId
      ? txn.sender_id!.trim()
      : `Unspecified Sender (${txn.sender_bank || 'UNKNOWN'})`;
    const dstLabel = hasReceiverId
      ? txn.receiver_id!.trim()
      : `Unspecified Receiver (${txn.receiver_bank || 'UNKNOWN'})`;

    const dstIsMerchant =
      txn.transaction_channel === 'QR_CODE' ||
      (txn.receiver_id ? txn.receiver_id.toUpperCase().includes('MERCH') : false);

    const neededNew = (nodeMap.has(srcKey) ? 0 : 1) + (nodeMap.has(dstKey) ? 0 : 1);
    if (nodeMap.size + neededNew > MAX_NODES) {
      truncated = true;
      continue;
    }

    accumulateNode(
      srcKey,
      srcLabel,
      hasSenderId ? 'SENDER' : 'BANK_HUB',
      txn.sender_bank,
      !hasSenderId,
      edgeStatus,
      prob,
      txn.transaction_amount
    );

    const initialDstRole: NodeRole = !hasReceiverId
      ? 'BANK_HUB'
      : dstIsMerchant
      ? 'MERCHANT'
      : 'RECEIVER';

    accumulateNode(
      dstKey,
      dstLabel,
      initialDstRole,
      txn.receiver_bank,
      !hasReceiverId,
      edgeStatus,
      prob,
      txn.transaction_amount
    );

    rawEdges.push({
      id: `${txn.transaction_id}_${rawEdges.length}`,
      transactionId: txn.transaction_id,
      source: srcKey,
      target: dstKey,
      amount: txn.transaction_amount,
      channel: txn.transaction_channel || 'UPI',
      transactionType: txn.transaction_type || 'TRANSFER',
      timestamp: txn.transaction_timestamp,
      edgeStatus,
      transactionStatus: txn.transaction_status || 'COMPLETED',
      rawRiskLevel: pred?.risk_level ?? null,
      calibratedProbability: pred ? pred.calibrated_probability : null,
      predictedClass: pred ? pred.predicted_class : null,
      modelName: pred?.model_name,
      modelConfiguration: pred?.model_configuration,
      predictionCount: countsByTxn.get(txn.transaction_id) || 0,
      parallelIndex: 0,
      parallelCount: 1,
    });
  }

  annotateParallelEdges(rawEdges);

  // Finalize entity classifications from exact per-entity transaction counts
  const finalizedPreLayout: Omit<GraphNode, 'position'>[] = Array.from(nodeMap.values()).map((n) => {
    const scoredCount =
      n.genuineCount + n.mediumRiskCount + n.highRiskNonFraudCount + n.fraudCount;
    const { classification, reason, fraudRatePct } = classifyEntityFromCounts({
      genuineCount: n.genuineCount,
      mediumRiskCount: n.mediumRiskCount,
      highRiskNonFraudCount: n.highRiskNonFraudCount,
      fraudCount: n.fraudCount,
      unscoredCount: n.unscoredCount,
      fraudVolume: n.fraudVolume,
    });

    // Only label a non-fallback receiver as MULE_SUSPECT if it actually meets HIGH_RISK rule
    const role: NodeRole =
      !n.isDerivedFromBankFallback &&
      classification === 'HIGH_RISK' &&
      n.role !== 'SENDER' &&
      n.role !== 'MERCHANT'
        ? 'MULE_SUSPECT'
        : n.role;

    return {
      ...n,
      role,
      entityClassification: classification,
      classificationReason: reason,
      scoredCount,
      fraudRatePct,
    };
  });

  const nodes = computeDeterministic3DLayout(finalizedPreLayout, rawEdges);
  const summary = computeNetworkSummary(nodes, rawEdges, {
    unmatchedPredictionCount,
    duplicatePredictionTransactions,
    missingEndpointEdgeCount,
  });

  return {
    nodes,
    edges: rawEdges,
    summary,
    isSyntheticSample: false,
    totalTransactionsEvaluated: rawEdges.length,
    truncatedForPerformance: truncated,
    dataSourceNote: `Live PostgreSQL graph: ${rawEdges.length} unique transactions, ${summary.fraudEdges} fraud (${summary.fraudPrevalencePct.toFixed(1)}%), ${summary.genuineEdges} genuine.`,
  };
}

/**
 * Clearly-labeled Synthetic Sample Topology for visual demonstration of multi-hop
 * UPI fraud attack archetypes (F01 ATO, F03 Smurfing, F08 Mule Sweep, Genuine P2M).
 */
export function buildSyntheticSampleNetwork(): NetworkGraphData {
  const now = new Date().toISOString();
  const sampleSpecs: Array<{
    txId: string;
    src: string;
    srcBank: string;
    dst: string;
    dstBank: string;
    dstRole?: NodeRole;
    amount: number;
    channel: string;
    txType: string;
    edgeStatus: EdgeStatus;
    prob: number;
    model: string;
  }> = [
    { txId: 'SAMPLE_F01_ATO', src: 'arjun.k@okicici (Sample)', srcBank: 'ICICI', dst: 'mule.hub01@yesbank (Sample)', dstBank: 'YES_BANK', amount: 88000, channel: 'APP_PAY', txType: 'TRANSFER', edgeStatus: 'FRAUD', prob: 0.984, model: 'Sample Archetype F01' },
    { txId: 'SAMPLE_F03_SMURF', src: 'arjun.k@okicici (Sample)', srcBank: 'ICICI', dst: 'mule.hub01@yesbank (Sample)', dstBank: 'YES_BANK', amount: 48000, channel: 'APP_PAY', txType: 'TRANSFER', edgeStatus: 'FRAUD', prob: 0.951, model: 'Sample Archetype F03' },
    { txId: 'SAMPLE_GEN_MIX1', src: 'arjun.k@okicici (Sample)', srcBank: 'ICICI', dst: 'freshmart.qr@hdfcbank (Sample)', dstBank: 'HDFC', dstRole: 'MERCHANT', amount: 640, channel: 'QR_CODE', txType: 'PAYMENT', edgeStatus: 'GENUINE', prob: 0.005, model: 'Sample Genuine P2M' },
    { txId: 'SAMPLE_F02_PHISH', src: 'meera.n@oksbi (Sample)', srcBank: 'SBI', dst: 'mule.hub01@yesbank (Sample)', dstBank: 'YES_BANK', amount: 48500, channel: 'COLLECT_MANDATE', txType: 'COLLECT_REQUEST', edgeStatus: 'FRAUD', prob: 0.861, model: 'Sample Archetype F02' },
    { txId: 'SAMPLE_F05_MED', src: 'karthik.r@okhdfc (Sample)', srcBank: 'HDFC', dst: 'mule.hub01@yesbank (Sample)', dstBank: 'YES_BANK', amount: 19500, channel: 'INTENT', txType: 'PAYMENT', edgeStatus: 'MEDIUM_RISK', prob: 0.142, model: 'Sample Archetype' },
    { txId: 'SAMPLE_F08_SWEEP', src: 'mule.hub01@yesbank (Sample)', srcBank: 'YES_BANK', dst: 'cashout.drop09@indusind (Sample)', dstBank: 'INDUSIND', amount: 150000, channel: 'APP_PAY', txType: 'TRANSFER', edgeStatus: 'FRAUD', prob: 0.992, model: 'Sample Archetype F08' },
    { txId: 'SAMPLE_F08_HOP2', src: 'mule.hub01@yesbank (Sample)', srcBank: 'YES_BANK', dst: 'layer.acct14@pnb (Sample)', dstBank: 'PNB', amount: 48500, channel: 'APP_PAY', txType: 'TRANSFER', edgeStatus: 'HIGH_RISK', prob: 0.785, model: 'Sample Archetype F08' },
    { txId: 'SAMPLE_GEN_QR1', src: 'priya.s@okaxis (Sample)', srcBank: 'AXIS', dst: 'freshmart.qr@hdfcbank (Sample)', dstBank: 'HDFC', dstRole: 'MERCHANT', amount: 1450, channel: 'QR_CODE', txType: 'PAYMENT', edgeStatus: 'GENUINE', prob: 0.008, model: 'Sample Genuine P2M' },
    { txId: 'SAMPLE_GEN_QR2', src: 'priya.s@okaxis (Sample)', srcBank: 'AXIS', dst: 'metro.transit@icici (Sample)', dstBank: 'ICICI', dstRole: 'MERCHANT', amount: 2800, channel: 'QR_CODE', txType: 'PAYMENT', edgeStatus: 'GENUINE', prob: 0.006, model: 'Sample Genuine P2M' },
    { txId: 'SAMPLE_GEN_QR3', src: 'dev.m@okhdfc (Sample)', srcBank: 'HDFC', dst: 'freshmart.qr@hdfcbank (Sample)', dstBank: 'HDFC', dstRole: 'MERCHANT', amount: 1400, channel: 'QR_CODE', txType: 'PAYMENT', edgeStatus: 'GENUINE', prob: 0.004, model: 'Sample Genuine P2M' },
    { txId: 'SAMPLE_GEN_QR4', src: 'dev.m@okhdfc (Sample)', srcBank: 'HDFC', dst: 'metro.transit@icici (Sample)', dstBank: 'ICICI', dstRole: 'MERCHANT', amount: 450, channel: 'INTENT', txType: 'PAYMENT', edgeStatus: 'GENUINE', prob: 0.011, model: 'Sample Genuine P2M' },
  ];

  // Reuse the exact same builder pipeline via synthetic DTOs so classification rules stay identical
  const txns: TransactionResponseItem[] = sampleSpecs.map((s, idx) => ({
    id: idx + 1,
    transaction_id: s.txId,
    transaction_timestamp: now,
    transaction_amount: s.amount,
    sender_id: s.src,
    receiver_id: s.dst,
    transaction_channel: s.channel,
    transaction_type: s.txType,
    sender_bank: s.srcBank,
    receiver_bank: s.dstBank,
    transaction_status: 'COMPLETED',
    created_at: now,
  }));

  const preds: PredictionResponseItem[] = sampleSpecs.map((s, idx) => ({
    id: idx + 1,
    transaction_id: s.txId,
    model_name: s.model,
    model_configuration: 'sample',
    raw_model_score: 0,
    calibrated_probability: s.prob,
    decision_threshold: 0.16,
    predicted_class: s.edgeStatus === 'FRAUD' ? 1 : 0,
    risk_level:
      s.edgeStatus === 'FRAUD'
        ? 'CRITICAL'
        : s.edgeStatus === 'HIGH_RISK'
        ? 'HIGH'
        : s.edgeStatus === 'MEDIUM_RISK'
        ? 'MEDIUM'
        : 'LOW',
    prediction_timestamp: now,
    inference_duration_ms: 1.0,
  }));

  const built = buildLiveNetworkGraph(txns, preds);

  return {
    ...built,
    isSyntheticSample: true,
    dataSourceNote:
      'SYNTHETIC SAMPLE VISUALIZATION — Illustrative multi-hop attack topology (not persisted banking data).',
  };
}
