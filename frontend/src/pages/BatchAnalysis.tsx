import React, { useMemo, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Download,
  ExternalLink,
  Search,
  Upload,
} from 'lucide-react';
import { extractErrorMessage } from '../services/api';
import { predictionService } from '../services/predictionService';
import type {
  BatchPredictionResponse,
  SinglePredictionResponse,
  TransactionPayload,
} from '../types/api';
import { escapeCsvCell, parseCsvText, type CsvRowIssue } from '../utils/csvParser';
import { Badge, RiskBadge } from '../components/common/Badge';
import { Button } from '../components/common/Button';
import { DataTable, type DataTableColumn } from '../components/common/DataTable';
import { ErrorBanner } from '../components/common/ErrorBanner';
import { PageHeader } from '../components/common/PageHeader';
import { Pagination } from '../components/common/Pagination';
import { SectionCard } from '../components/common/SectionCard';
import { SkeletonMetricCard, SkeletonTable } from '../components/common/Skeleton';
import { StatCard } from '../components/common/StatCard';
import { useToast } from '../components/common/ToastProvider';
import { HumanExplanationCard } from '../components/explain/HumanExplanationCard';

const REQUIRED_ML_HEADERS = [
  'step',
  'amount',
  'hour_of_day',
  'day_of_week',
  'channel',
  'transaction_type',
  'is_weekend',
  'sender_state',
  'device_app_version_outdated',
  'is_device_rooted',
  'is_vpn_or_proxy',
  'sender_account_age_days',
  'sender_balance_before',
  'ip_reputation_score',
  'geo_distance_from_home_km',
  'geo_distance_from_last_txn_km',
  'speed_from_last_txn_kmh',
  'sender_historical_txn_count',
  'sender_historical_avg_amount',
  'sender_historical_std_amount',
  'sender_historical_max_amount',
  'amount_to_historical_avg_ratio',
  'amount_to_historical_max_ratio',
  'balance_utilization_ratio',
  'txn_count_last_10m',
  'txn_amount_sum_last_10m',
  'txn_count_last_1h',
  'txn_amount_sum_last_1h',
  'txn_count_last_24h',
  'txn_amount_sum_last_24h',
  'receiver_age_days',
  'device_distinct_users_count',
  'receiver_is_merchant',
  'is_interbank',
  'is_emulator',
  'is_unusual_location',
  'is_first_interaction_with_receiver',
  'is_nocturnal_transaction',
  'is_new_device_for_user',
  'merchant_category',
  'sender_bank',
  'receiver_bank',
  'device_os',
  'network_type',
  'sim_card_carrier',
  'receiver_inflow_to_outflow_ratio_24h',
  'receiver_distinct_senders_last_24h',
] as const;

const NUMERIC_REQUIRED_FIELDS = [
  'step',
  'amount',
  'hour_of_day',
  'day_of_week',
  'sender_account_age_days',
  'sender_balance_before',
  'ip_reputation_score',
] as const;

const MAX_BATCH_BACKEND_ROWS = 1000;
const MAX_BATCH_FILE_BYTES = 25 * 1024 * 1024;
const RESULTS_PAGE_SIZE = 20;

interface ScoredTableRow {
  idx: number;
  prediction: SinglePredictionResponse;
}

export const BatchAnalysis: React.FC = () => {
  const navigate = useNavigate();
  const toast = useToast();
  const fileInputRef = useRef<HTMLInputElement>(null);

  const [modelId, setModelId] = useState<'optimized_lightgbm_app' | 'optimized_catboost_combined'>(
    'optimized_lightgbm_app'
  );
  const [file, setFile] = useState<File | null>(null);
  const [parsedRows, setParsedRows] = useState<Record<string, string | number>[]>([]);
  const [totalFileRows, setTotalFileRows] = useState<number>(0);
  const [missingHeaders, setMissingHeaders] = useState<string[]>([]);
  const [rowIssues, setRowIssues] = useState<CsvRowIssue[]>([]);
  const [exceededLimitCount, setExceededLimitCount] = useState<number>(0);
  const [txIdValidation, setTxIdValidation] = useState<{
    duplicates: string[];
    csvRowIds: string[];
    sameUserExisting: boolean;
    crossUserExisting: boolean;
  }>({ duplicates: [], csvRowIds: [], sameUserExisting: false, crossUserExisting: false });

  const [loading, setLoading] = useState<boolean>(false);
  const [statusLabel, setStatusLabel] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [batchResults, setBatchResults] = useState<BatchPredictionResponse | null>(null);
  const [expandedRowIdx, setExpandedRowIdx] = useState<number | null>(null);

  // Result Filters & Pagination
  const [resultFilter, setResultFilter] = useState<'ALL' | 'FRAUD' | 'GENUINE' | 'HIGH_CRITICAL'>(
    'ALL'
  );
  const [txFilter, setTxFilter] = useState<string>('');
  const [resultPage, setResultPage] = useState<number>(1);

  const handleDownloadTemplate = () => {
    const sampleRows = [
      '142,2400.0,14,3,QR_CODE,PAYMENT,0,MAHARASHTRA,0,0,0,850,45000.0,0.05,4.5,1.2,1.0,45,1850.0,600.0,8500.0,1.29,0.28,0.05,0,0.0,1,2400.0,3,6200.0,1200,1,1,1,0,0,0,0,0,GROCERY,HDFC,ICICI,ANDROID,4G,JIO,1.05,4',
      '312,87500.0,3,6,APP_PAY,COLLECT_REQUEST,1,KARNATAKA,1,1,1,180,92000.0,0.94,185.0,240.0,420.0,12,4200.0,1500.0,15000.0,20.83,5.83,0.95,4,87500.0,5,98000.0,8,145000.0,15,3,0,1,1,1,1,1,1,P2P_TRANSFER,SBI,YES_BANK,ANDROID,5G,AIRTEL,14.8,28',
      '88,450.0,18,1,QR_CODE,PAYMENT,0,TAMIL_NADU,0,0,0,1200,18500.0,0.04,2.1,0.5,0.5,95,650.0,250.0,3200.0,0.69,0.14,0.02,0,0.0,1,450.0,3,1200.0,1800,1,1,1,0,0,0,0,0,DINING,AXIS,KOTAK,IOS,WIFI,VI,0.98,2',
    ];
    const csvContent = [REQUIRED_ML_HEADERS.join(','), ...sampleRows].join('\n');
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const url = window.URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.setAttribute('download', 'upi_batch_template.csv');
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    window.URL.revokeObjectURL(url);
    toast.info('Downloaded 47-feature UPI batch CSV template.');
  };

  const resetParsedState = () => {
    setParsedRows([]);
    setTotalFileRows(0);
    setMissingHeaders([]);
    setRowIssues([]);
    setExceededLimitCount(0);
    setBatchResults(null);
    setExpandedRowIdx(null);
    setResultPage(1);
  };

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const uploadedFile = e.target.files?.[0];
    if (!uploadedFile) return;

    if (!uploadedFile.name.toLowerCase().endsWith('.csv')) {
      setError('Please select a valid .csv file.');
      toast.error('Only .csv files are supported for batch scoring.');
      return;
    }

    if (uploadedFile.size === 0) {
      setError('Selected CSV file is empty (0 bytes).');
      toast.error('Uploaded file is empty.');
      return;
    }

    if (uploadedFile.size > MAX_BATCH_FILE_BYTES) {
      setError('CSV file exceeds the 25 MB client guard. Please split oversized files.');
      toast.error('CSV exceeds 25 MB file limit.');
      return;
    }

    setFile(uploadedFile);
    setError(null);
    resetParsedState();

    const reader = new FileReader();
    reader.onload = (event) => {
      const text = String(event.target?.result || '');
      const parsed = parseCsvText(text);

      if (parsed.syntaxError) {
        setError(parsed.syntaxError);
        toast.error('CSV parsing error detected.');
        return;
      }

      const headerSet = new Set(parsed.headers);
      const missing = REQUIRED_ML_HEADERS.filter((req) => !headerSet.has(req));
      setMissingHeaders(missing);

      const collectedIssues: CsvRowIssue[] = [...parsed.issues];
      const validRows: Record<string, string | number>[] = [];

      parsed.rows.forEach((rowObj, i) => {
        const rowNumber = i + 1;
        const rowErrors: string[] = [];

        if (missing.length === 0) {
          NUMERIC_REQUIRED_FIELDS.forEach((field) => {
            const v = rowObj[field];
            if (v === '' || typeof v !== 'number' || !Number.isFinite(v)) {
              rowErrors.push(`invalid numeric '${field}'`);
            }
          });
          if (typeof rowObj.amount === 'number' && rowObj.amount <= 0) {
            rowErrors.push(`amount must be > 0`);
          }
        }

        const hasStructuralIssue = parsed.issues.some((iss) => iss.rowNumber === rowNumber);
        const txLabel = rowObj.transaction_id || rowObj.Transaction_ID;
        if (rowErrors.length > 0) {
          collectedIssues.push({
            rowNumber,
            reason: `${txLabel ? `[${txLabel}] ` : ''}${rowErrors.join('; ')}`,
          });
        } else if (!hasStructuralIssue) {
          validRows.push(rowObj);
        }
      });

      // 1b. Detect transaction ID patterns within parsed rows
      const csvRowIds: string[] = [];
      const txIdSeen = new Set<string>();
      const txIdDuplicates: string[] = [];

      parsedRows.forEach((row, i) => {
        const txFromRow = row.transaction_id || row.Transaction_ID;
        if (txFromRow) {
          const txStr = String(txFromRow);
          csvRowIds.push(txStr);
          if (txIdSeen.has(txStr)) {
            if (!txIdDuplicates.includes(txStr)) {
              txIdDuplicates.push(txStr);
            }
          } else {
            txIdSeen.add(txStr);
          }
        }
      });

      setTxIdValidation({
        duplicates: txIdDuplicates,
        csvRowIds,
        sameUserExisting: false, // will be assessed server-side
        crossUserExisting: false, // will be assessed server-side
      });

      setTotalFileRows(parsed.rawRowCount);
      setRowIssues(collectedIssues);

      if (missing.length > 0) {
        setError(
          `Schema mismatch: missing ${missing.length} required ML feature column(s) (${missing
            .slice(0, 5)
            .join(', ')}${missing.length > 5 ? ', ...' : ''}).`
        );
        return;
      }

      if (validRows.length > MAX_BATCH_BACKEND_ROWS) {
        setExceededLimitCount(validRows.length - MAX_BATCH_BACKEND_ROWS);
        setParsedRows(validRows.slice(0, MAX_BATCH_BACKEND_ROWS));
      } else {
        setParsedRows(validRows);
      }

      if (validRows.length === 0) {
        setError('No valid rows remain after schema and field validation.');
      } else {
        toast.info(
          `Validated ${Math.min(validRows.length, MAX_BATCH_BACKEND_ROWS)} row(s) cleanly with RFC 4180 CSV parser.`
        );
      }
    };
    reader.readAsText(uploadedFile);
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  const handleRunBatch = async () => {
    if (parsedRows.length === 0 || missingHeaders.length > 0) {
      setError('Upload a valid CSV conforming to the 47-feature raw schema before running.');
      return;
    }

    setLoading(true);
    setError(null);
    setExpandedRowIdx(null);
    setResultPage(1);
    setStatusLabel(`Submitting ${parsedRows.length} validated transaction payloads to ${modelId}...`);

    try {
      const sanitizedTransactions = parsedRows.map((r, i) => ({
        ...r,
        transaction_id: r.transaction_id
          ? String(r.transaction_id)
          : r.Transaction_ID
            ? String(r.Transaction_ID)
            : `BATCH_TXN_${String(i + 1).padStart(4, '0')}`,
      }));

      const res = await predictionService.predictBatch({
        transactions: sanitizedTransactions as unknown as TransactionPayload[],
        model_id: modelId,
      });

      setBatchResults(res);
      setStatusLabel(null);
      toast.success(
        `Scored ${res.summary.total_transactions} transactions (${res.summary.predicted_fraud_count} flagged fraud in ${res.total_batch_latency_ms.toFixed(1)} ms).`
      );
    } catch (err: unknown) {
      const msg = extractErrorMessage(err);
      setError(msg);
      setStatusLabel(null);
      toast.error(msg);
    } finally {
      setLoading(false);
    }
  };

  const handleExportResults = () => {
    if (!batchResults) return;
    const headerRow = [
      'transaction_id',
      'predicted_class',
      'predicted_label',
      'calibrated_probability',
      'risk_level',
      'raw_margin_score',
      'primary_reason',
    ]
      .map(escapeCsvCell)
      .join(',');

    const dataRows = batchResults.predictions.map((p) => {
      const reason =
        p.top_risk_reasons?.[0]?.reason ||
        p.top_mitigating_reasons?.[0]?.reason ||
        p.explanation_summary ||
        '';
      return [
        p.transaction_id || '',
        p.predicted_class,
        p.predicted_label,
        p.calibrated_probability,
        p.risk_level,
        p.raw_margin_score,
        reason,
      ]
        .map(escapeCsvCell)
        .join(',');
    });

    const blob = new Blob([[headerRow, ...dataRows].join('\n')], {
      type: 'text/csv;charset=utf-8;',
    });
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `upi_batch_predictions_${modelId}.csv`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    window.URL.revokeObjectURL(url);
    toast.success(`Exported ${batchResults.predictions.length} scored predictions to CSV.`);
  };

  const filteredPredictions = useMemo<ScoredTableRow[]>(() => {
    if (!batchResults) return [];
    const query = txFilter.trim().toLowerCase();
    return batchResults.predictions
      .map((prediction, idx) => ({ idx, prediction }))
      .filter(({ idx, prediction }) => {
        if (resultFilter === 'FRAUD' && prediction.predicted_class !== 1) return false;
        if (resultFilter === 'GENUINE' && prediction.predicted_class !== 0) return false;
        if (
          resultFilter === 'HIGH_CRITICAL' &&
          prediction.risk_level !== 'HIGH' &&
          prediction.risk_level !== 'CRITICAL'
        ) {
          return false;
        }
        if (query) {
          const txId = (prediction.transaction_id || `TXN_${idx + 1}`).toLowerCase();
          return txId.includes(query);
        }
        return true;
      });
  }, [batchResults, resultFilter, txFilter]);

  const totalResultPages = Math.max(1, Math.ceil(filteredPredictions.length / RESULTS_PAGE_SIZE));
  const safeResultPage = Math.min(resultPage, totalResultPages);
  const pagedResults = filteredPredictions.slice(
    (safeResultPage - 1) * RESULTS_PAGE_SIZE,
    safeResultPage * RESULTS_PAGE_SIZE
  );

  const resultColumns: DataTableColumn<ScoredTableRow>[] = [
    {
      key: 'txId',
      header: 'Transaction ID',
      render: ({ idx, prediction }) => (
        <span className="font-mono font-medium text-text-primary whitespace-nowrap">
          {prediction.transaction_id || `TXN_${idx + 1}`}
        </span>
      ),
    },
    {
      key: 'verdict',
      header: 'Verdict',
      render: ({ prediction }) => (
        <Badge
          variant={prediction.predicted_class === 1 ? 'FRAUD' : 'GENUINE'}
          label={prediction.predicted_label}
        />
      ),
    },
    {
      key: 'prob',
      header: 'Probability',
      render: ({ prediction }) => (
        <span className="font-mono font-semibold text-text-primary tabular-nums whitespace-nowrap">
          {(prediction.calibrated_probability * 100).toFixed(2)}%
        </span>
      ),
    },
    {
      key: 'risk',
      header: 'Risk',
      render: ({ prediction }) => <RiskBadge level={prediction.risk_level} />,
    },
    {
      key: 'reason',
      header: 'Primary Driver',
      render: ({ prediction }) => {
        const primaryReason =
          prediction.top_risk_reasons?.[0]?.reason ||
          prediction.top_mitigating_reasons?.[0]?.reason ||
          prediction.explanation_summary ||
          '—';
        return (
          <span className="text-[11px] text-text-primary block max-w-[260px] truncate" title={primaryReason}>
            {primaryReason}
          </span>
        );
      },
    },
    {
      key: 'margin',
      header: 'Margin f(x)',
      align: 'right',
      render: ({ prediction }) => (
        <span className="font-mono text-text-secondary tabular-nums whitespace-nowrap">
          {prediction.raw_margin_score.toFixed(4)}
        </span>
      ),
    },
    {
      key: 'actions',
      header: 'Actions',
      align: 'right',
      render: ({ idx, prediction }) => {
        const isExpanded = expandedRowIdx === idx;
        return (
          <div className="inline-flex items-center gap-1.5">
            <Button
              size="sm"
              variant="secondary"
              leftIcon={
                isExpanded ? (
                  <ChevronUp className="w-3 h-3" aria-hidden="true" />
                ) : (
                  <ChevronDown className="w-3 h-3" aria-hidden="true" />
                )
              }
              onClick={() => setExpandedRowIdx(isExpanded ? null : idx)}
            >
              {isExpanded ? 'Hide' : 'Why Flagged?'}
            </Button>
            {prediction.transaction_id && (
              <Button
                size="sm"
                variant="outline"
                leftIcon={<ExternalLink className="w-3 h-3 text-teal" aria-hidden="true" />}
                onClick={() =>
                  navigate(`/investigations/${encodeURIComponent(prediction.transaction_id!)}`)
                }
              >
                Investigate
              </Button>
            )}
          </div>
        );
      },
    },
  ];

  const expandedRow =
    expandedRowIdx !== null && batchResults
      ? batchResults.predictions[expandedRowIdx] || null
      : null;

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Section 09 // High-Throughput Batch Engine"
        title="Batch Transaction Auditing"
        description="RFC 4180 CSV parser & vectorized scoring workspace supporting up to 1,000 UPI payloads per batch with strict schema validation, Platt calibration, and PostgreSQL persistence."
        actions={
          <Button
            variant="secondary"
            size="sm"
            leftIcon={<Download className="w-3.5 h-3.5 text-teal" aria-hidden="true" />}
            onClick={handleDownloadTemplate}
          >
            Download 47-Feature CSV Template
          </Button>
        }
      />

      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

      {/* Transaction ID Validation Diagnostics */}
      {(txIdValidation.duplicates.length > 0 || txIdValidation.csvRowIds.length > 0) && (
        <div className="rounded-sm border border-purple/40 bg-purple/10 p-4 space-y-2 text-xs">
          <div className="flex items-center gap-2 font-mono font-semibold text-purple">
            <AlertTriangle className="w-4 h-4 shrink-0" aria-hidden="true" />
            <span>Transaction ID Diagnostics</span>
          </div>
          {txIdValidation.duplicates.length > 0 && (
            <div className="space-y-1">
              <p className="text-text-secondary font-mono text-[11px]">
                Duplicate transaction ID(s) detected within uploaded CSV:
              </p>
              <ul className="list-disc list-inside font-mono text-[10px] text-text-primary max-h-28 overflow-y-auto">
                {txIdValidation.duplicates.map((id) => (
                  <li key={id}>
                    "{id}"
                  </li>
                ))}
              </ul>
              <p className="text-text-secondary text-[10px] mt-1">
                Duplicate IDs may cause conflicts during batch scoring. Consider using unique IDs per transaction.
              </p>
            </div>
          )}
          {txIdValidation.csvRowIds.length > 0 && txIdValidation.duplicates.length === 0 && (
            <p className="text-text-secondary font-mono text-[10px]">
              No duplicate transaction IDs found in CSV. {txIdValidation.csvRowIds.length} row(s) have transaction IDs.
            </p>
          )}
        </div>
      )}

      {/* Row Validation / Limit Diagnostics */}
      {(rowIssues.length > 0 || exceededLimitCount > 0) && (
        <div className="rounded-sm border border-amber/40 bg-amber/10 p-4 space-y-2 text-xs">
          <div className="flex items-center gap-2 font-mono font-semibold text-amber">
            <AlertTriangle className="w-4 h-4 shrink-0" aria-hidden="true" />
            <span>CSV Validation Diagnostics (Invalid Rows Highlighted, Never Silently Discarded)</span>
          </div>
          {exceededLimitCount > 0 && (
            <p className="text-text-primary leading-relaxed">
              Backend batch endpoint enforces a <strong>{MAX_BATCH_BACKEND_ROWS}-row limit</strong> per request.{' '}
              <strong>{parsedRows.length}</strong> valid rows are queued for scoring;{' '}
              <strong>{exceededLimitCount}</strong> excess rows remain excluded until split into a second CSV.
            </p>
          )}
          {rowIssues.length > 0 && (
            <div className="space-y-1">
              <p className="text-text-secondary">
                {rowIssues.length} row(s) reported structural or numeric issues:
              </p>
              <ul className="list-disc list-inside font-mono text-[11px] text-text-primary max-h-28 overflow-y-auto">
                {rowIssues.slice(0, 12).map((iss, i) => (
                  <li key={`${iss.rowNumber}-${i}`}>
                    Row {iss.rowNumber}: {iss.reason}
                  </li>
                ))}
                {rowIssues.length > 12 && (
                  <li>...and {rowIssues.length - 12} additional malformed row(s).</li>
                )}
              </ul>
            </div>
          )}
        </div>
      )}

      {/* Upload Workspace & Model Config */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <SectionCard
          className="lg:col-span-4"
          eyebrow="Step 1"
          title="Select Machine Learning Engine"
        >
          <div className="space-y-3">
            <label
              className={`block p-3.5 border rounded-sm cursor-pointer transition-colors ${
                modelId === 'optimized_lightgbm_app'
                  ? 'border-teal bg-teal/12'
                  : 'border-border bg-surface-elevated hover:border-teal/50'
              }`}
            >
              <div className="flex items-center justify-between">
                <span className="font-semibold text-xs text-text-primary">
                  LightGBM (App-Only)
                </span>
                <input
                  type="radio"
                  name="batchModel"
                  value="optimized_lightgbm_app"
                  checked={modelId === 'optimized_lightgbm_app'}
                  onChange={() => setModelId('optimized_lightgbm_app')}
                  className="text-teal"
                />
              </div>
              <p className="text-[11px] font-mono text-text-secondary mt-1">
                93 Features · Operating threshold t* = 0.1600
              </p>
            </label>

            <label
              className={`block p-3.5 border rounded-sm cursor-pointer transition-colors ${
                modelId === 'optimized_catboost_combined'
                  ? 'border-cyan bg-cyan/12'
                  : 'border-border bg-surface-elevated hover:border-cyan/50'
              }`}
            >
              <div className="flex items-center justify-between">
                <span className="font-semibold text-xs text-text-primary">
                  CatBoost (Combined)
                </span>
                <input
                  type="radio"
                  name="batchModel"
                  value="optimized_catboost_combined"
                  checked={modelId === 'optimized_catboost_combined'}
                  onChange={() => setModelId('optimized_catboost_combined')}
                  className="text-cyan"
                />
              </div>
              <p className="text-[11px] font-mono text-text-secondary mt-1">
                95 Features · Operating threshold t* = 0.9500
              </p>
            </label>

            <p className="text-[10px] font-mono text-text-secondary pt-2 border-t border-border-subtle leading-relaxed">
              Every scored transaction is atomically persisted to your PostgreSQL audit registry and fraud alert queue.
            </p>
          </div>
        </SectionCard>

        <SectionCard
          className="lg:col-span-8"
          eyebrow="Step 2"
          title="RFC 4180 CSV Upload & Schema Validation"
        >
          <div className="space-y-4">
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="w-full border border-dashed border-border hover:border-teal bg-surface-elevated rounded-sm p-8 text-center cursor-pointer transition-colors"
            >
              <input
                type="file"
                ref={fileInputRef}
                onChange={handleFileUpload}
                accept=".csv"
                className="hidden"
                aria-label="Upload batch CSV file"
              />
              <Upload className="w-7 h-7 text-teal mx-auto mb-2" aria-hidden="true" />
              <p className="font-medium text-xs text-text-primary">
                {file ? file.name : 'Select or drop CSV transaction dataset'}
              </p>
              <p className="text-[11px] font-mono text-text-secondary mt-1">
                Up to {MAX_BATCH_BACKEND_ROWS.toLocaleString()} rows per batch · RFC 4180 quoted/multiline CSV compliant · 47 raw features
              </p>
            </button>

            {file && (
              <div className="pt-2 border-t border-border-subtle flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                <div className="space-y-0.5 text-xs font-mono">
                  <span className="text-teal flex items-center gap-1.5 font-medium">
                    <CheckCircle2 className="w-4 h-4 shrink-0" aria-hidden="true" />
                    Validated {parsedRows.length} of {totalFileRows} parsed row(s)
                  </span>
                  {rowIssues.length > 0 && (
                    <span className="text-amber text-[11px] block">
                      {rowIssues.length} invalid/mismatched row(s) excluded and flagged above
                    </span>
                  )}
                </div>

                <Button
                  variant="primary"
                  size="md"
                  loading={loading}
                  loadingText="Scoring Batch..."
                  disabled={parsedRows.length === 0 || missingHeaders.length > 0}
                  onClick={handleRunBatch}
                >
                  Score {parsedRows.length} Transactions
                </Button>
              </div>
            )}

            {statusLabel && (
              <div
                role="status"
                aria-live="polite"
                className="p-3 rounded-sm border border-cyan/35 bg-cyan/10 text-xs font-mono text-cyan"
              >
                {statusLabel}
              </div>
            )}
          </div>
        </SectionCard>
      </div>

      {/* Loading Skeleton */}
      {loading && (
        <div className="space-y-4">
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            {Array.from({ length: 4 }).map((_, idx) => (
              <SkeletonMetricCard key={idx} />
            ))}
          </div>
          <SkeletonTable rows={6} columns={6} />
        </div>
      )}

      {/* Results Section */}
      {!loading && batchResults && (
        <div className="space-y-5">
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
            <StatCard
              title="Total Scored"
              value={batchResults.summary.total_transactions.toLocaleString()}
              subtitle={`Threshold t* = ${batchResults.summary.operating_threshold.toFixed(2)}`}
              accent="teal"
            />
            <StatCard
              title="Flagged Fraud"
              value={`${batchResults.summary.predicted_fraud_count} (${batchResults.summary.fraud_prevalence_pct.toFixed(1)}%)`}
              subtitle="Threshold exceeded"
              accent="red"
            />
            <StatCard
              title="Genuine Cleared"
              value={batchResults.summary.predicted_genuine_count.toLocaleString()}
              subtitle="Below operating t*"
              accent="teal"
            />
            <StatCard
              title="High / Critical Risk"
              value={batchResults.summary.high_or_critical_risk_count.toLocaleString()}
              subtitle={`Avg p_cal: ${(batchResults.summary.average_calibrated_probability * 100).toFixed(2)}%`}
              accent="amber"
            />
            <StatCard
              title="Batch Latency"
              value={`${batchResults.total_batch_latency_ms.toFixed(1)} ms`}
              subtitle="Vectorized throughput"
              accent="cyan"
            />
          </div>

          <SectionCard
            noPadding
            eyebrow="Batch Evaluation Ledger"
            title={`Scored Transactions (${filteredPredictions.length} matching of ${batchResults.predictions.length})`}
            actions={
              <div className="flex flex-wrap items-center gap-2">
                <div className="relative">
                  <Search
                    className="w-3.5 h-3.5 text-text-secondary absolute left-2.5 top-2.5 pointer-events-none"
                    aria-hidden="true"
                  />
                  <input
                    type="text"
                    value={txFilter}
                    onChange={(e) => {
                      setTxFilter(e.target.value);
                      setResultPage(1);
                    }}
                    placeholder="Filter TxID..."
                    aria-label="Filter scored batch results by Transaction ID"
                    className="aml-input pl-8 pr-2.5 w-40 font-mono"
                  />
                </div>
                <select
                  aria-label="Filter scored batch results by verdict or risk"
                  value={resultFilter}
                  onChange={(e) => {
                    setResultFilter(e.target.value as typeof resultFilter);
                    setResultPage(1);
                  }}
                  className="aml-input w-40 font-mono"
                >
                  <option value="ALL">All Results</option>
                  <option value="FRAUD">Fraud Only</option>
                  <option value="GENUINE">Genuine Only</option>
                  <option value="HIGH_CRITICAL">High &amp; Critical Risk</option>
                </select>
                <Button
                  size="sm"
                  variant="primary"
                  leftIcon={<Download className="w-3.5 h-3.5" aria-hidden="true" />}
                  onClick={handleExportResults}
                >
                  Export Scored CSV
                </Button>
              </div>
            }
          >
            <DataTable
              columns={resultColumns}
              data={pagedResults}
              keyExtractor={(item) => item.idx}
              caption="Batch transaction fraud predictions"
              emptyTitle="No Matching Batch Rows"
              emptyMessage="Adjust your verdict or Transaction ID filter to view scored predictions."
              className="border-0 shadow-none rounded-none"
            />

            {expandedRow && expandedRowIdx !== null && (
              <div className="p-5 border-t border-border bg-sidebar/70">
                <HumanExplanationCard
                  transactionId={expandedRow.transaction_id || `TXN_${expandedRowIdx + 1}`}
                  verdict={expandedRow.predicted_label}
                  probability={expandedRow.calibrated_probability}
                  riskLevel={expandedRow.risk_level}
                  summary={expandedRow.explanation_summary}
                  riskReasons={expandedRow.top_risk_reasons}
                  mitigatingReasons={expandedRow.top_mitigating_reasons}
                  recommendedActions={expandedRow.recommended_actions}
                  evidenceDistinction={expandedRow.evidence_distinction}
                  snapshotSource="batch_vectorized_shap"
                  compact
                />
              </div>
            )}

            <Pagination
              currentPage={safeResultPage}
              totalPages={totalResultPages}
              totalItems={filteredPredictions.length}
              pageSize={RESULTS_PAGE_SIZE}
              onPageChange={(next) => {
                setResultPage(next);
                setExpandedRowIdx(null);
              }}
            />
          </SectionCard>
        </div>
      )}
    </div>
  );
};
