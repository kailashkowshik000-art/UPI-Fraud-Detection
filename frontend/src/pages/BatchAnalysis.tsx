import axios from 'axios';
import React, { useEffect, useMemo, useRef, useState } from 'react';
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
import { apiClient, extractErrorMessage } from '../services/api';
import { predictionService } from '../services/predictionService';
import type {
  BatchComparisonResponse,
  BatchPredictionResponse,
  CsvInspectionResponse,
  SinglePredictionResponse,
} from '../types/api';
import { escapeCsvCell } from '../utils/csvParser';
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
import { ModelDisagreementWorkspace } from '../components/batch/ModelDisagreementWorkspace';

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
  const [workspaceId, setWorkspaceId] = useState<'private' | 'shared_demo'>('private');
  const [file, setFile] = useState<File | null>(null);
  const [inspection, setInspection] = useState<CsvInspectionResponse | null>(null);
  const [inspecting, setInspecting] = useState<boolean>(false);

  const [loading, setLoading] = useState<boolean>(false);
  const [comparing, setComparing] = useState<boolean>(false);
  const [statusLabel, setStatusLabel] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [batchResults, setBatchResults] = useState<BatchPredictionResponse | null>(null);
  const [comparisonResults, setComparisonResults] = useState<BatchComparisonResponse | null>(null);
  const [disagreementRefreshSignal, setDisagreementRefreshSignal] = useState<number>(0);
  const [expandedRowIdx, setExpandedRowIdx] = useState<number | null>(null);

  // Result Filters & Pagination
  const [resultFilter, setResultFilter] = useState<'ALL' | 'FRAUD' | 'GENUINE' | 'HIGH_CRITICAL'>(
    'ALL'
  );
  const [txFilter, setTxFilter] = useState<string>('');
  const [resultPage, setResultPage] = useState<number>(1);

  const runCsvInspection = async (targetFile: File, targetModelId: string) => {
    setInspecting(true);
    setError(null);
    setStatusLabel(`Inspecting ${targetFile.name} columns, aliases, and derived features...`);
    try {
      const report = await predictionService.inspectBatchCsv(targetFile, targetModelId);
      setInspection(report);
      setStatusLabel(null);
      if (report.can_score) {
        toast.info(
          `Detected ${report.total_columns_detected} columns (${report.mapped_count} mapped, ${report.derived_count} derived). Ready to score ${report.valid_rows_count} row(s).`
        );
      } else {
        toast.warning('CSV inspection found missing essential source fields or zero valid rows.');
      }
    } catch (err: unknown) {
      const msg = extractErrorMessage(err);
      setInspection(null);
      setError(msg);
      setStatusLabel(null);
      toast.error(msg);
    } finally {
      setInspecting(false);
    }
  };

  useEffect(() => {
    if (file) {
      void runCsvInspection(file, modelId);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [modelId]);

  const handleDownloadTemplate = async () => {
    try {
      const response = await apiClient.get<string>('/predict/batch/template', {
        params: { model_id: modelId },
        responseType: 'text' as const,
      });
      const blob = new Blob([response.data], { type: 'text/csv;charset=utf-8;' });
      const url = window.URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.setAttribute('download', `upi_batch_template_${modelId}.csv`);
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      window.URL.revokeObjectURL(url);
      toast.info(`Downloaded flexible CSV template for ${modelId}.`);
    } catch (err: unknown) {
      const msg = extractErrorMessage(err);
      toast.error(msg);
    }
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
    setBatchResults(null);
    setComparisonResults(null);
    setExpandedRowIdx(null);
    setResultPage(1);
    void runCsvInspection(uploadedFile, modelId);
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  const handleRunBatch = async () => {
    if (!file || !inspection || !inspection.can_score) {
      setError('Upload a CSV with all essential source fields satisfied before scoring.');
      return;
    }

    setLoading(true);
    setError(null);
    setExpandedRowIdx(null);
    setResultPage(1);
    setStatusLabel(
      `Scoring ${inspection.valid_rows_count} valid transaction(s) with ${modelId} in ${
        workspaceId === 'shared_demo' ? 'Shared Demo Workspace' : 'Private Workspace'
      }...`
    );

    try {
      const res = await predictionService.uploadBatchCsv(file, modelId, workspaceId);
      setBatchResults(res);
      setStatusLabel(null);
      toast.success(
        `Scored ${res.summary.total_transactions} transactions (${res.summary.predicted_fraud_count} flagged fraud in ${res.total_batch_latency_ms.toFixed(1)} ms).`
      );
    } catch (err: unknown) {
      let msg = extractErrorMessage(err);
      if (axios.isAxiosError(err) && err.response?.status === 404) {
        msg =
          'Model comparison endpoint (/api/v1/predict/batch/compare) returned 404 Not Found. Restart the backend API server to load the updated route.';
      }
      setError(msg);
      setStatusLabel(null);
    } finally {
      setLoading(false);
    }
  };

  const handleCompareModels = async () => {
    if (!file) {
      setError('Upload a CSV file before running a cross-model comparison.');
      return;
    }
    setComparing(true);
    setError(null);
    setStatusLabel('Comparing LightGBM (App-Only, 93f, t*=0.16) vs. CatBoost (Combined, 95f, t*=0.95)...');
    try {
      const res = await predictionService.compareBatchCsv(
        file,
        'optimized_lightgbm_app',
        'optimized_catboost_combined',
        workspaceId
      );
      setComparisonResults(res);
      setDisagreementRefreshSignal((n) => n + 1);
      setStatusLabel(null);
      toast.success(
        `Compared ${res.total_transactions} transactions: ${res.agreement_pct.toFixed(1)}% agreement (${res.disagreement_count} disagreement(s)).`
      );
    } catch (err: unknown) {
      let msg = extractErrorMessage(err);
      if (axios.isAxiosError(err) && err.response?.status === 404) {
        msg =
          'Model comparison endpoint (/api/v1/predict/batch/compare) returned 404 Not Found. Restart the backend API server to load the updated route.';
      }
      setError(msg);
      setStatusLabel(null);
    } finally {
      setComparing(false);
    }
  };

  const handleExportResults = () => {
    if (!batchResults) return;
    const headerRow = [
      'batch_id',
      'transaction_id',
      'model_id',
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
        batchResults.batch_id || '',
        p.transaction_id || '',
        p.model_id,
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
        eyebrow="Section 09 // Flexible Batch Intelligence Engine"
        title="Batch Transaction Auditing"
        description="Intelligent CSV ingestion supporting variable column counts, alias normalization, automatic feature engineering, and isolated per-user or shared demonstration scoring."
        actions={
          <Button
            variant="secondary"
            size="sm"
            leftIcon={<Download className="w-3.5 h-3.5 text-teal" aria-hidden="true" />}
            onClick={() => void handleDownloadTemplate()}
          >
            Download Flexible CSV Template
          </Button>
        }
      />

      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

      {/* Upload Workspace & Model Config */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <SectionCard
          className="lg:col-span-4"
          eyebrow="Step 1"
          title="Engine & Workspace Scope"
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

            <div className="pt-2 border-t border-border-subtle space-y-1.5">
              <label
                htmlFor="batch-workspace-select"
                className="block text-[11px] font-mono uppercase tracking-wider text-text-secondary"
              >
                Ownership &amp; Workspace Mode
              </label>
              <select
                id="batch-workspace-select"
                value={workspaceId}
                onChange={(e) => setWorkspaceId(e.target.value as 'private' | 'shared_demo')}
                className="aml-input w-full font-mono text-xs"
              >
                <option value="private">Private Workspace (Owner-Isolated)</option>
                <option value="shared_demo">Shared Demo Workspace (Cross-User Safe)</option>
              </select>
              <p className="text-[10px] font-mono text-text-secondary leading-relaxed">
                {workspaceId === 'shared_demo'
                  ? 'Shared demo transactions can be independently scored by multiple analysts without overwriting each other.'
                  : 'Private transactions are strictly isolated to your user account.'}
              </p>
            </div>
          </div>
        </SectionCard>

        <SectionCard
          className="lg:col-span-8"
          eyebrow="Step 2"
          title="Flexible CSV Upload & Feature Mapping"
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
                Supports variable column counts, aliases &amp; extra columns · Up to {MAX_BATCH_BACKEND_ROWS.toLocaleString()} rows per batch
              </p>
            </button>

            {inspection && (
              <div className="rounded-sm border border-border bg-surface-elevated p-4 space-y-3 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2 font-mono font-semibold text-text-primary">
                    {inspection.can_score ? (
                      <CheckCircle2 className="w-4 h-4 text-teal shrink-0" aria-hidden="true" />
                    ) : (
                      <AlertTriangle className="w-4 h-4 text-amber shrink-0" aria-hidden="true" />
                    )}
                    <span>CSV Processing Summary</span>
                  </div>
                  <span className="font-mono text-[11px] text-text-secondary">
                    Model: <strong className="text-text-primary">{inspection.model_id}</strong> ·{' '}
                    Status:{' '}
                    <strong className={inspection.can_score ? 'text-teal' : 'text-amber'}>
                      {inspection.can_score ? 'READY TO SCORE' : 'NEEDS INPUT'}
                    </strong>
                  </span>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-2 font-mono text-[11px]">
                  <div className="p-2 rounded-sm bg-sidebar border border-border-subtle">
                    <div className="text-text-secondary text-[10px]">Rows</div>
                    <div className="text-text-primary font-semibold">{inspection.total_rows_detected}</div>
                  </div>
                  <div className="p-2 rounded-sm bg-sidebar border border-border-subtle">
                    <div className="text-text-secondary text-[10px]">Columns</div>
                    <div className="text-text-primary font-semibold">{inspection.total_columns_detected}</div>
                  </div>
                  <div className="p-2 rounded-sm bg-sidebar border border-border-subtle">
                    <div className="text-text-secondary text-[10px]">Valid / Invalid</div>
                    <div className="text-text-primary font-semibold">
                      <span className="text-teal">{inspection.valid_rows_count}</span> /{' '}
                      <span className={inspection.invalid_rows_count > 0 ? 'text-amber' : 'text-text-secondary'}>
                        {inspection.invalid_rows_count}
                      </span>
                    </div>
                  </div>
                  <div className="p-2 rounded-sm bg-sidebar border border-border-subtle">
                    <div className="text-text-secondary text-[10px]">Mapped</div>
                    <div className="text-teal font-semibold">{inspection.mapped_count}</div>
                  </div>
                  <div className="p-2 rounded-sm bg-sidebar border border-border-subtle">
                    <div className="text-text-secondary text-[10px]">Derived</div>
                    <div className="text-cyan font-semibold">{inspection.derived_count}</div>
                  </div>
                  <div className="p-2 rounded-sm bg-sidebar border border-border-subtle">
                    <div className="text-text-secondary text-[10px]">Ignored Extra</div>
                    <div className="text-text-secondary font-semibold">{inspection.ignored_count}</div>
                  </div>
                  <div className="p-2 rounded-sm bg-sidebar border border-border-subtle">
                    <div className="text-text-secondary text-[10px]">Missing Essential</div>
                    <div className={inspection.missing_count > 0 ? 'text-danger font-semibold' : 'text-teal font-semibold'}>
                      {inspection.missing_count}
                    </div>
                  </div>
                </div>

                <ul className="space-y-1 text-[11px] font-mono text-text-secondary">
                  {inspection.status_messages.map((msg, i) => (
                    <li key={i}>• {msg}</li>
                  ))}
                </ul>

                {inspection.derived_features.length > 0 && (
                  <div className="text-[11px] font-mono text-cyan">
                    Auto-derived features: {inspection.derived_features.join(', ')}
                  </div>
                )}

                {inspection.ignored_columns.length > 0 && (
                  <div className="text-[11px] font-mono text-text-secondary">
                    Ignored extra columns (preserved in audit snapshot): {inspection.ignored_columns.join(', ')}
                  </div>
                )}

                {inspection.missing_essential_fields.length > 0 && (
                  <div className="p-3 rounded-sm border border-amber/40 bg-amber/10 space-y-1">
                    <div className="font-mono font-semibold text-amber text-[11px]">
                      Missing Essential Source Information:
                    </div>
                    <ul className="list-disc list-inside text-[11px] font-mono text-text-primary max-h-32 overflow-y-auto">
                      {inspection.missing_essential_fields.map((m) => (
                        <li key={m.field}>
                          <strong>{m.field}</strong>: {m.reason} ({m.resolution})
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                {inspection.duplicate_transaction_ids.length > 0 && (
                  <div className="p-2.5 rounded-sm border border-purple/40 bg-purple/10 text-[11px] font-mono text-purple">
                    Duplicate transaction IDs detected in CSV: {inspection.duplicate_transaction_ids.join(', ')}
                  </div>
                )}

                {inspection.row_issues.length > 0 && (
                  <div className="p-2.5 rounded-sm border border-amber/40 bg-amber/10 text-[11px] font-mono text-amber max-h-28 overflow-y-auto">
                    {inspection.row_issues.slice(0, 8).map((iss, idx) => (
                      <div key={idx}>
                        Row {iss.row_number}: {iss.reason}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}

            {file && inspection && (
              <div className="pt-2 border-t border-border-subtle flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                <div className="text-xs font-mono text-text-secondary">
                  File: <span className="text-text-primary">{inspection.filename || file.name}</span>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <Button
                    variant="secondary"
                    size="md"
                    loading={comparing}
                    loadingText="Comparing..."
                    disabled={inspecting || loading}
                    onClick={() => void handleCompareModels()}
                  >
                    Compare Both Models
                  </Button>
                  <Button
                    variant="primary"
                    size="md"
                    loading={loading || inspecting}
                    loadingText={inspecting ? 'Inspecting CSV...' : 'Scoring Batch...'}
                    disabled={!inspection.can_score || inspecting || comparing}
                    onClick={() => void handleRunBatch()}
                  >
                    Score {inspection.valid_rows_count} Transactions
                  </Button>
                </div>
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
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-6 gap-4">
            <StatCard
              title="Total Analysed"
              value={batchResults.summary.total_transactions.toLocaleString()}
              subtitle={batchResults.batch_id || `t* = ${batchResults.summary.operating_threshold.toFixed(2)}`}
              accent="teal"
            />
            <StatCard
              title="Fraudulent"
              value={`${batchResults.summary.predicted_fraud_count} (${batchResults.summary.fraud_prevalence_pct.toFixed(1)}%)`}
              subtitle="Threshold exceeded"
              accent="red"
            />
            <StatCard
              title="Genuine"
              value={batchResults.summary.predicted_genuine_count.toLocaleString()}
              subtitle="Below operating t*"
              accent="teal"
            />
            <StatCard
              title="High Risk"
              value={(batchResults.summary.high_risk_count ?? 0).toLocaleString()}
              subtitle="Elevated risk tier"
              accent="amber"
            />
            <StatCard
              title="Critical Risk"
              value={(batchResults.summary.critical_risk_count ?? 0).toLocaleString()}
              subtitle={`p_cal >= 80%`}
              accent="red"
            />
            <StatCard
              title="Duration & Model"
              value={`${batchResults.total_batch_latency_ms.toFixed(1)} ms`}
              subtitle={batchResults.model_id}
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

      {/* Cross-Model Comparison Results */}
      {!comparing && comparisonResults && (
        <SectionCard
          eyebrow="Cross-Model Diagnostic Comparison"
          title={`LightGBM App-Only vs. CatBoost Combined (${comparisonResults.total_transactions} transactions)`}
        >
          <div className="space-y-4">
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
              <StatCard
                title="Model Agreement"
                value={`${comparisonResults.agreement_pct.toFixed(1)}%`}
                subtitle={`${comparisonResults.agreement_count} of ${comparisonResults.total_transactions} match`}
                accent="teal"
              />
              <StatCard
                title="Disagreements"
                value={comparisonResults.disagreement_count.toLocaleString()}
                subtitle={`LGB-only: ${comparisonResults.primary_only_fraud_count} · CB-only: ${comparisonResults.secondary_only_fraud_count}`}
                accent="amber"
              />
              <StatCard
                title="LightGBM (App-Only)"
                value={`${comparisonResults.primary_model.fraud_count} Fraud / ${comparisonResults.primary_model.genuine_count} Genuine`}
                subtitle={`t*=${comparisonResults.primary_model.operating_threshold.toFixed(4)} · Avg p=${(comparisonResults.primary_model.average_probability * 100).toFixed(2)}%`}
                accent="cyan"
              />
              <StatCard
                title="CatBoost (Combined)"
                value={`${comparisonResults.secondary_model.fraud_count} Fraud / ${comparisonResults.secondary_model.genuine_count} Genuine`}
                subtitle={`t*=${comparisonResults.secondary_model.operating_threshold.toFixed(4)} · Avg p=${(comparisonResults.secondary_model.average_probability * 100).toFixed(2)}%`}
                accent="red"
              />
            </div>

            <div className="overflow-x-auto border border-border rounded-sm">
              <table className="w-full text-left border-collapse text-xs font-mono">
                <thead className="bg-surface-elevated text-text-secondary border-b border-border">
                  <tr>
                    <th className="px-3 py-2">Transaction ID</th>
                    {comparisonResults.has_ground_truth && <th className="px-3 py-2">Actual</th>}
                    <th className="px-3 py-2">LightGBM Prob</th>
                    <th className="px-3 py-2">LightGBM Pred</th>
                    <th className="px-3 py-2">CatBoost Prob</th>
                    <th className="px-3 py-2">CatBoost Pred</th>
                    <th className="px-3 py-2">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border-subtle">
                  {comparisonResults.rows.slice(0, 50).map((row) => (
                    <tr key={row.transaction_id} className={row.disagreement ? 'bg-amber/10' : ''}>
                      <td className="px-3 py-2 text-text-primary">{row.transaction_id}</td>
                      {comparisonResults.has_ground_truth && (
                        <td className="px-3 py-2">
                          <Badge
                            variant={row.actual_label === 1 ? 'FRAUD' : 'GENUINE'}
                            label={row.actual_label === 1 ? 'FRAUD' : 'GENUINE'}
                          />
                        </td>
                      )}
                      <td className="px-3 py-2 tabular-nums">{(row.primary_probability * 100).toFixed(2)}%</td>
                      <td className="px-3 py-2">
                        <Badge
                          variant={row.primary_prediction === 'FRAUD' ? 'FRAUD' : 'GENUINE'}
                          label={row.primary_prediction}
                        />
                      </td>
                      <td className="px-3 py-2 tabular-nums">{(row.secondary_probability * 100).toFixed(2)}%</td>
                      <td className="px-3 py-2">
                        <Badge
                          variant={row.secondary_prediction === 'FRAUD' ? 'FRAUD' : 'GENUINE'}
                          label={row.secondary_prediction}
                        />
                      </td>
                      <td className="px-3 py-2">
                        {row.disagreement ? (
                          <span className="text-amber font-semibold">DISAGREE</span>
                        ) : (
                          <span className="text-teal">AGREE</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </SectionCard>
      )}

      {/* Model Disagreement Investigation Workspace */}
      <ModelDisagreementWorkspace
        activeBatchId={comparisonResults?.batch_id}
        refreshSignal={disagreementRefreshSignal}
      />
    </div>
  );
};
