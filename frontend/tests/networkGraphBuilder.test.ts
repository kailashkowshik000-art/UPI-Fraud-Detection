/**
 * frontend/tests/networkGraphBuilder.test.ts — Stage 12.6 Data Integrity Validation Suite
 * =======================================================================================
 * Validates all 9 required graph integrity scenarios using Node's native test runner:
 *   1. Only genuine transactions
 *   2. One fraudulent transaction
 *   3. Sender with multiple genuine transactions and one fraudulent transaction
 *   4. Receiver associated with multiple senders (innocent vs fraudulent)
 *   5. Duplicate predictions for one transaction
 *   6. Transactions without predictions (UNSCORED)
 *   7. Missing sender or receiver identifiers
 *   8. Empty database
 *   9. Incorrect prediction-to-transaction relationships (orphan predictions)
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildLiveNetworkGraph,
  classifyEdgeStatus,
  classifyEntityFromCounts,
} from '../src/utils/networkGraphBuilder.ts';
import type { TransactionResponseItem, PredictionResponseItem } from '../src/types/api.ts';

function makeTxn(
  id: string,
  sender: string | null,
  receiver: string | null,
  amount = 1000,
  senderBank = 'HDFC',
  receiverBank = 'ICICI',
  channel = 'APP_PAY'
): TransactionResponseItem {
  return {
    id: Number(id.replace(/\D/g, '')) || 1,
    transaction_id: id,
    transaction_timestamp: '2026-12-01T12:00:00Z',
    transaction_amount: amount,
    sender_id: sender,
    receiver_id: receiver,
    transaction_channel: channel,
    transaction_type: 'TRANSFER',
    sender_bank: senderBank,
    receiver_bank: receiverBank,
    transaction_status: 'COMPLETED',
    created_at: '2026-12-01T12:00:00Z',
  };
}

function makePred(
  id: number,
  txnId: string,
  predictedClass: number,
  riskLevel: string,
  prob: number,
  ts = '2026-12-01T12:00:01Z'
): PredictionResponseItem {
  return {
    id,
    transaction_id: txnId,
    model_name: 'optimized_lightgbm_app',
    model_configuration: 'application_only',
    raw_model_score: predictedClass === 1 ? 5.2 : -4.5,
    calibrated_probability: prob,
    decision_threshold: 0.16,
    predicted_class: predictedClass,
    risk_level: riskLevel,
    prediction_timestamp: ts,
    inference_duration_ms: 1.1,
  };
}

test('1. Graph with only genuine transactions marks all edges and entities GENUINE', () => {
  const txns = [
    makeTxn('TXN_1', 'SENDER_A', 'MERCH_1', 450, 'HDFC', 'HDFC', 'QR_CODE'),
    makeTxn('TXN_2', 'SENDER_B', 'MERCH_1', 800, 'SBI', 'HDFC', 'QR_CODE'),
  ];
  const preds = [
    makePred(1, 'TXN_1', 0, 'LOW', 0.002),
    makePred(2, 'TXN_2', 0, 'LOW', 0.004),
  ];

  const graph = buildLiveNetworkGraph(txns, preds);
  assert.equal(graph.edges.length, 2);
  assert.equal(graph.nodes.length, 3);
  assert.ok(graph.edges.every((e) => e.edgeStatus === 'GENUINE'));
  assert.ok(graph.nodes.every((n) => n.entityClassification === 'GENUINE'));
  assert.equal(graph.summary.fraudEdges, 0);
  assert.equal(graph.summary.genuineEdges, 2);
  assert.equal(graph.summary.suspiciousEntities, 0);
  assert.equal(graph.summary.fraudPrevalencePct, 0);
});

test('2. Graph with one fraudulent transaction colors only its edge FRAUD and aggregates entity accurately', () => {
  const txns = [makeTxn('TXN_10', 'SENDER_ATO', 'MULE_10', 88000)];
  const preds = [makePred(10, 'TXN_10', 1, 'CRITICAL', 0.99)];

  const graph = buildLiveNetworkGraph(txns, preds);
  assert.equal(graph.edges.length, 1);
  assert.equal(graph.edges[0].edgeStatus, 'FRAUD');
  assert.equal(graph.summary.fraudEdges, 1);
  assert.equal(graph.summary.fraudPrevalencePct, 100);
  // 100% fraud share with ₹88,000 (>= ₹50,000) escalates to HIGH_RISK under documented rule
  assert.ok(graph.nodes.every((n) => n.entityClassification === 'HIGH_RISK'));

  // Small single fraud (< ₹50,000) stays FRAUD_ASSOCIATED rather than HIGH_RISK
  const smallGraph = buildLiveNetworkGraph(
    [makeTxn('TXN_11', 'SENDER_SMALL', 'REC_SMALL', 12000)],
    [makePred(11, 'TXN_11', 1, 'HIGH', 0.45)]
  );
  assert.ok(smallGraph.nodes.every((n) => n.entityClassification === 'FRAUD_ASSOCIATED'));
});

test('3. Sender with multiple genuine txns and 1 fraud txn does NOT taint genuine edges as fraud', () => {
  const txns = [
    makeTxn('TXN_1', 'SENDER_MIXED', 'MERCH_GROCERY', 350, 'HDFC', 'HDFC', 'QR_CODE'),
    makeTxn('TXN_2', 'SENDER_MIXED', 'MERCH_TRANSIT', 120, 'HDFC', 'ICICI', 'QR_CODE'),
    makeTxn('TXN_3', 'SENDER_MIXED', 'MERCH_DINING', 950, 'HDFC', 'AXIS', 'QR_CODE'),
    makeTxn('TXN_4', 'SENDER_MIXED', 'REC_SUSPECT', 15000, 'HDFC', 'YES_BANK', 'APP_PAY'),
  ];
  const preds = [
    makePred(1, 'TXN_1', 0, 'LOW', 0.003),
    makePred(2, 'TXN_2', 0, 'LOW', 0.004),
    makePred(3, 'TXN_3', 0, 'LOW', 0.008),
    makePred(4, 'TXN_4', 1, 'CRITICAL', 0.92),
  ];

  const graph = buildLiveNetworkGraph(txns, preds);
  const sender = graph.nodes.find((n) => n.id === 'S:SENDER_MIXED')!;
  const grocery = graph.nodes.find((n) => n.id === 'R:MERCH_GROCERY')!;
  const transit = graph.nodes.find((n) => n.id === 'R:MERCH_TRANSIT')!;

  // Sender has 25% fraud rate (1/4) -> FRAUD_ASSOCIATED, NOT HIGH_RISK
  assert.equal(sender.entityClassification, 'FRAUD_ASSOCIATED');
  assert.equal(sender.genuineCount, 3);
  assert.equal(sender.fraudCount, 1);

  // Innocent counterparties remain strictly GENUINE
  assert.equal(grocery.entityClassification, 'GENUINE');
  assert.equal(transit.entityClassification, 'GENUINE');

  // Genuine edges remain GENUINE; only TXN_4 edge is FRAUD
  const e1 = graph.edges.find((e) => e.transactionId === 'TXN_1')!;
  const e2 = graph.edges.find((e) => e.transactionId === 'TXN_2')!;
  const e3 = graph.edges.find((e) => e.transactionId === 'TXN_3')!;
  const e4 = graph.edges.find((e) => e.transactionId === 'TXN_4')!;
  assert.equal(e1.edgeStatus, 'GENUINE');
  assert.equal(e2.edgeStatus, 'GENUINE');
  assert.equal(e3.edgeStatus, 'GENUINE');
  assert.equal(e4.edgeStatus, 'FRAUD');
  assert.equal(graph.summary.fraudPrevalencePct, 25);
});

test('4. Receiver associated with multiple senders keeps innocent sender GENUINE while flagging mule receiver', () => {
  const txns = [
    makeTxn('TXN_1', 'SENDER_INNOCENT', 'HUB_RECEIVER', 1000),
    makeTxn('TXN_2', 'SENDER_BAD_1', 'HUB_RECEIVER', 60000),
    makeTxn('TXN_3', 'SENDER_BAD_2', 'HUB_RECEIVER', 70000),
    makeTxn('TXN_4', 'SENDER_MED', 'HUB_RECEIVER', 8000),
  ];
  const preds = [
    makePred(1, 'TXN_1', 0, 'LOW', 0.01),
    makePred(2, 'TXN_2', 1, 'CRITICAL', 0.98),
    makePred(3, 'TXN_3', 1, 'CRITICAL', 0.97),
    makePred(4, 'TXN_4', 0, 'MEDIUM', 0.11),
  ];

  const graph = buildLiveNetworkGraph(txns, preds);
  const innocent = graph.nodes.find((n) => n.id === 'S:SENDER_INNOCENT')!;
  const medSender = graph.nodes.find((n) => n.id === 'S:SENDER_MED')!;
  const hub = graph.nodes.find((n) => n.id === 'R:HUB_RECEIVER')!;

  assert.equal(innocent.entityClassification, 'GENUINE');
  assert.equal(medSender.entityClassification, 'RISK_ASSOCIATED');
  assert.equal(hub.entityClassification, 'HIGH_RISK'); // 2/4 = 50% fraud & >= 2 fraud txns
  assert.equal(hub.role, 'MULE_SUSPECT');

  // Verify innocent edge stays GENUINE even though target is HIGH_RISK MULE_SUSPECT
  const innocentEdge = graph.edges.find((e) => e.transactionId === 'TXN_1')!;
  assert.equal(innocentEdge.edgeStatus, 'GENUINE');
  assert.equal(graph.edges.find((e) => e.transactionId === 'TXN_4')!.edgeStatus, 'MEDIUM_RISK');
});

test('5. Duplicate predictions for one transaction deduplicate deterministically to latest prediction', () => {
  const txns = [makeTxn('TXN_DUP', 'SENDER_D', 'REC_D', 2500)];
  const preds = [
    makePred(1, 'TXN_DUP', 1, 'CRITICAL', 0.85, '2026-12-01T10:00:00Z'),
    makePred(2, 'TXN_DUP', 0, 'LOW', 0.01, '2026-12-01T10:05:00Z'), // Newer evaluation clears txn
    makePred(3, 'TXN_DUP', 0, 'LOW', 0.02, '2026-12-01T10:02:00Z'),
  ];

  const graph = buildLiveNetworkGraph(txns, preds);
  assert.equal(graph.edges.length, 1);
  assert.equal(graph.edges[0].edgeStatus, 'GENUINE');
  assert.equal(graph.edges[0].calibratedProbability, 0.01);
  assert.equal(graph.edges[0].predictionCount, 3);
  assert.equal(graph.summary.duplicatePredictionTransactions, 1);
  assert.equal(graph.summary.fraudEdges, 0);
});

test('6. Transactions without predictions are marked UNSCORED, never defaulted to GENUINE or FRAUD', () => {
  const txns = [
    makeTxn('TXN_NO_PRED', 'SENDER_U', 'REC_U', 4500),
    makeTxn('TXN_SCORED', 'SENDER_U', 'REC_G', 500),
  ];
  const preds = [makePred(1, 'TXN_SCORED', 0, 'LOW', 0.005)];

  const graph = buildLiveNetworkGraph(txns, preds);
  const unscoredEdge = graph.edges.find((e) => e.transactionId === 'TXN_NO_PRED')!;
  const recU = graph.nodes.find((n) => n.id === 'R:REC_U')!;
  const senderU = graph.nodes.find((n) => n.id === 'S:SENDER_U')!;

  assert.equal(unscoredEdge.edgeStatus, 'UNSCORED');
  assert.equal(unscoredEdge.calibratedProbability, null);
  assert.equal(recU.entityClassification, 'UNSCORED');
  assert.equal(senderU.entityClassification, 'GENUINE'); // 1 scored genuine + 1 unscored
  assert.equal(senderU.unscoredCount, 1);
  assert.equal(graph.summary.unscoredEdges, 1);
  assert.equal(graph.summary.unscoredEntities, 1);
});

test('7. Missing sender or receiver identifiers are explicitly flagged as fallback nodes', () => {
  const txns = [makeTxn('TXN_NULL_IDS', null, null, 87500, 'SBI', 'CANARA')];
  const preds = [makePred(1, 'TXN_NULL_IDS', 1, 'CRITICAL', 0.99)];

  const graph = buildLiveNetworkGraph(txns, preds);
  assert.equal(graph.nodes.length, 2);
  assert.ok(graph.nodes.every((n) => n.isDerivedFromBankFallback === true));
  assert.ok(graph.nodes.some((n) => n.label.includes('Unspecified Sender (SBI)')));
  assert.ok(graph.nodes.some((n) => n.label.includes('Unspecified Receiver (CANARA)')));
  assert.equal(graph.summary.missingEndpointEdgeCount, 1);
});

test('8. Empty database yields clean empty graph and zeroed metrics', () => {
  const graph = buildLiveNetworkGraph([], []);
  assert.equal(graph.nodes.length, 0);
  assert.equal(graph.edges.length, 0);
  assert.equal(graph.summary.totalEntities, 0);
  assert.equal(graph.summary.totalEdges, 0);
  assert.equal(graph.summary.fraudPrevalencePct, 0);
  assert.equal(graph.summary.suspiciousEntities, 0);
});

test('9. Orphan predictions without matching transactions do not fabricate graph edges', () => {
  const txns = [makeTxn('TXN_REAL', 'SENDER_R', 'REC_R', 300)];
  const preds = [
    makePred(1, 'TXN_REAL', 0, 'LOW', 0.002),
    makePred(2, 'TXN_NONEXISTENT_ORPHAN', 1, 'CRITICAL', 0.999),
  ];

  const graph = buildLiveNetworkGraph(txns, preds);
  assert.equal(graph.edges.length, 1);
  assert.equal(graph.summary.fraudEdges, 0);
  assert.equal(graph.summary.unmatchedPredictionCount, 1);
  assert.equal(graph.nodes.find((n) => n.id === 'S:SENDER_R')!.entityClassification, 'GENUINE');
});

test('Helper sanity checks: classifyEdgeStatus and classifyEntityFromCounts cover HIGH_RISK non-fraud', () => {
  assert.equal(classifyEdgeStatus(null), 'UNSCORED');
  assert.equal(
    classifyEdgeStatus(makePred(1, 'T', 0, 'HIGH', 0.72)),
    'HIGH_RISK'
  );
  const res = classifyEntityFromCounts({
    genuineCount: 1,
    mediumRiskCount: 0,
    highRiskNonFraudCount: 2,
    fraudCount: 0,
    unscoredCount: 0,
    fraudVolume: 0,
  });
  assert.equal(res.classification, 'HIGH_RISK');
});
