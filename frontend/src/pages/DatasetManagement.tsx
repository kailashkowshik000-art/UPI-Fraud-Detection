import React, { useEffect, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Columns,
  Database,
  Download,
  FileSpreadsheet,
  Filter,
  FolderClock,
  Info,
  ShieldCheck,
  Upload,
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { extractErrorMessage } from '../services/api';
import { datasetService } from '../services/datasetService';
import type {
  DatasetPreviewResponse,
  DatasetSessionSummary,
  DatasetUploadResponse,
  PreviewRowItem,
} from '../types/api';
import { Badge } from '../components/common/Badge';
import { Button } from '../components/common/Button';
import { EmptyState } from '../components/common/EmptyState';
import { ErrorBanner } from '../components/common/ErrorBanner';
import { PageHeader } from '../components/common/PageHeader';
import { Pagination } from '../components/common/Pagination';
import { SectionCard } from '../components/common/SectionCard';
import { SkeletonCard, SkeletonTable } from '../components/common/Skeleton';
import { StatCard } from '../components/common/StatCard';
import { useToast } from '../components/common/ToastProvider';

type PreviewTab = 'side_by_side' | 'cleaned_only' | 'raw_only' | 'column_stats';
type FilterMode = 'all' | 'modified_only' | 'flagged_only';
type DatasetWorkflowStage =
  | 'initial'
  | 'uploading'
  | 'processing'
  | 'complete'
  | 'failed'
  | 'downloaded';

function severityStyle(severity: string) {
  if (severity === 'CLEANED') {
    return 'bg-teal/15 text-teal border-teal/40';
  }
  if (severity === 'FLAGGED') {
    return 'bg-fraud/15 text-fraud border-fraud/40';
  }
  if (severity === 'PRESERVED') {
    return 'bg-amber/15 text-amber border-amber/40';
  }
  return 'bg-cyan/15 text-cyan border-cyan/40';
}

function roleBadgeStyle(role: string) {
  if (role === 'target') return 'bg-fraud/15 text-fraud border-fraud/40';
  if (role === 'quarantined_metadata') return 'bg-amber/15 text-amber border-amber/40';
  if (role === 'identifier' || role === 'temporal_source') {
    return 'bg-text-secondary/15 text-text-secondary border-text-secondary/35';
  }
  if (role === 'ml_input') return 'bg-teal/15 text-teal border-teal/40';
  return 'bg-surface-elevated text-text-primary border-border';
}

function rowStatusBadge(status: PreviewRowItem['status']) {
  if (status === 'REMOVED_DUPLICATE') {
    return 'bg-fraud/20 text-fraud border-fraud/40';
  }
  if (status === 'FLAGGED') {
    return 'bg-amber/20 text-amber border-amber/40';
  }
  if (status === 'MODIFIED') {
    return 'bg-cyan/20 text-cyan border-cyan/40';
  }
  return 'bg-surface-elevated text-text-secondary border-border';
}

const WORKFLOW_STEPS: Array<{ key: string; label: string }> = [
  { key: 'upload', label: '1. Initial Upload' },
  { key: 'processing', label: '2. Schema & Audit Processing' },
  { key: 'complete', label: '3. Cleaning Complete' },
  { key: 'downloaded', label: '4. Download Ready' },
];

export const DatasetManagement: React.FC = () => {
  const navigate = useNavigate();
  const toast = useToast();
  const { user } = useAuth();
  const isViewer = (user?.role || 'analyst').toLowerCase() === 'viewer';
  const fileInputRef = useRef<HTMLInputElement>(null);

  const [sessions, setSessions] = useState<DatasetSessionSummary[]>([]);
  const [datasetData, setDatasetData] = useState<DatasetUploadResponse | null>(null);
  const [preview, setPreview] = useState<DatasetPreviewResponse | null>(null);
  const [activeTab, setActiveTab] = useState<PreviewTab>('side_by_side');
  const [filterMode, setFilterMode] = useState<FilterMode>('all');
  const [pageSize, setPageSize] = useState<number>(25);

  const [workflowStage, setWorkflowStage] = useState<DatasetWorkflowStage>('initial');
  const [previewLoading, setPreviewLoading] = useState<boolean>(false);
  const [downloading, setDownloading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const uploading = workflowStage === 'uploading' || workflowStage === 'processing';

  const loadSessionHistory = async () => {
    try {
      const list = await datasetService.listSessions();
      setSessions(list.sessions || []);
    } catch {
      // Optional session history should not block empty upload workflow
    }
  };

  useEffect(() => {
    loadSessionHistory();
  }, []);

  const handleOpenSavedSession = async (sessionId: string) => {
    if (!sessionId) return;
    try {
      setWorkflowStage('processing');
      setError(null);
      const summary = await datasetService.getSummary(sessionId);
      setDatasetData(summary);
      setPreview(summary.initial_preview);
      setFilterMode('all');
      setPageSize(summary.initial_preview.page_size || 25);
      setWorkflowStage('complete');
      toast.info(`Loaded isolated workspace session: ${summary.overview.dataset_name}`);
    } catch (err: unknown) {
      const msg = extractErrorMessage(err);
      setError(msg);
      setWorkflowStage('failed');
      toast.error(msg);
    }
  };

  const handleFileSelected = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    if (!file.name.toLowerCase().endsWith('.csv')) {
      const msg = 'Validation failed: please select a valid .csv dataset file.';
      setError(msg);
      setWorkflowStage('failed');
      toast.error(msg);
      return;
    }

    if (file.size === 0) {
      const msg = 'Validation failed: selected CSV file is empty (0 bytes).';
      setError(msg);
      setWorkflowStage('failed');
      toast.error(msg);
      return;
    }

    if (file.size > 50 * 1024 * 1024) {
      const msg = 'Validation failed: CSV exceeds the 50 MB workspace size guard.';
      setError(msg);
      setWorkflowStage('failed');
      toast.error(msg);
      return;
    }

    try {
      setWorkflowStage('uploading');
      setError(null);
      // Transition cleanly from upload to server cleaning inspection feedback
      const progressTimer = window.setTimeout(() => {
        setWorkflowStage((cur) => (cur === 'uploading' ? 'processing' : cur));
      }, 300);

      const res = await datasetService.uploadDataset(file);
      window.clearTimeout(progressTimer);

      setDatasetData(res);
      setPreview(res.initial_preview);
      setFilterMode('all');
      setPageSize(res.initial_preview.page_size || 25);
      setWorkflowStage('complete');
      toast.success(
        `Cleaned ${res.overview.dataset_name} (${res.overview.cleaned_rows.toLocaleString()} rows, schema: ${res.schema_classification.detected_schema}).`
      );
      await loadSessionHistory();
    } catch (err: unknown) {
      const msg = extractErrorMessage(err);
      setError(msg);
      setWorkflowStage('failed');
      toast.error(msg);
    } finally {
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const fetchPreviewPage = async (
    nextPage: number,
    nextSize: number = pageSize,
    nextFilter: FilterMode = filterMode
  ) => {
    if (!datasetData) return;
    try {
      setPreviewLoading(true);
      const p = await datasetService.getPreview(
        datasetData.overview.session_id,
        nextPage,
        nextSize,
        nextFilter
      );
      setPreview(p);
    } catch (err: unknown) {
      const msg = extractErrorMessage(err);
      setError(msg);
      toast.error(msg);
    } finally {
      setPreviewLoading(false);
    }
  };

  const handleFilterChange = (mode: FilterMode) => {
    setFilterMode(mode);
    fetchPreviewPage(1, pageSize, mode);
  };

  const handlePageSizeChange = (size: number) => {
    setPageSize(size);
    fetchPreviewPage(1, size, filterMode);
  };

  const handleDownloadCleaned = async () => {
    if (!datasetData) return;
    try {
      setDownloading(true);
      await datasetService.downloadCleanedCsv(
        datasetData.overview.session_id,
        `cleaned_${datasetData.overview.dataset_name}`
      );
      setWorkflowStage('downloaded');
      toast.success(`Downloaded cleaned_${datasetData.overview.dataset_name}`);
    } catch (err: unknown) {
      const msg = extractErrorMessage(err);
      setError(msg);
      toast.error(msg);
    } finally {
      setDownloading(false);
    }
  };

  const stageStatusBadge = () => {
    switch (workflowStage) {
      case 'uploading':
        return <Badge variant="UNDER_REVIEW" label="Uploading CSV" />;
      case 'processing':
        return <Badge variant="UNDER_REVIEW" label="Processing & Cleaning" />;
      case 'complete':
        return <Badge variant="RESOLVED" label="Cleaning Complete · Download Ready" />;
      case 'downloaded':
        return <Badge variant="RESOLVED" label="Downloaded" />;
      case 'failed':
        return <Badge variant="CRITICAL" label="Validation Failed" />;
      default:
        return <Badge variant="default" label="Initial Upload" />;
    }
  };

  const renderDataTable = (
    title: string,
    rows: PreviewRowItem[],
    columns: string[],
    columnDtypes: Record<string, string>,
    isRaw: boolean
  ) => (
    <div className="aml-panel overflow-hidden">
      <div className="px-4 py-3 bg-surface-elevated border-b border-border flex items-center justify-between gap-2">
        <div>
          <span className="font-mono text-[10px] uppercase tracking-wider text-teal block">
            {isRaw ? 'Uploaded Source Snapshot' : 'Human-Readable Cleaned Output'}
          </span>
          <h4 className="text-xs font-semibold text-text-primary">{title}</h4>
        </div>
        <span className="font-mono text-[10px] text-text-secondary tabular-nums">
          {rows.length} rows × {columns.length} cols
        </span>
      </div>

      <div className="overflow-x-auto max-h-[460px]">
        <table className="w-full text-[11px] text-left font-mono border-collapse">
          <thead className="bg-sidebar text-text-secondary border-b border-border sticky top-0 z-10">
            <tr>
              <th scope="col" className="px-3 py-2 whitespace-nowrap border-r border-border">
                Row #
              </th>
              <th scope="col" className="px-3 py-2 whitespace-nowrap border-r border-border">
                Audit Status
              </th>
              {columns.map((col) => (
                <th
                  key={col}
                  scope="col"
                  className="px-3 py-2 whitespace-nowrap border-r border-border-subtle"
                >
                  <div className="text-text-primary font-semibold">{col}</div>
                  <div className="text-[9px] text-cyan font-normal">
                    {columnDtypes[col] || 'string'}
                  </div>
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-border-subtle">
            {rows.length === 0 ? (
              <tr>
                <td colSpan={columns.length + 2} className="px-4 py-8 text-center text-text-secondary">
                  No rows match the selected filter on this page.
                </td>
              </tr>
            ) : (
              rows.map((row) => {
                const modSet = new Set(row.modified_columns);
                const flagSet = new Set(row.flagged_columns);
                const isRemoved = row.status === 'REMOVED_DUPLICATE';
                return (
                  <tr
                    key={`${isRaw ? 'raw' : 'clean'}-${row.original_row_number}`}
                    title={row.flags_detail.join(' | ')}
                    className={`hover:bg-surface-elevated/60 ${
                      isRemoved && isRaw ? 'bg-fraud/10 opacity-75' : ''
                    }`}
                  >
                    <td className="px-3 py-1.5 text-text-secondary border-r border-border whitespace-nowrap tabular-nums">
                      #{row.original_row_number}
                    </td>
                    <td className="px-3 py-1.5 border-r border-border whitespace-nowrap">
                      <span
                        className={`px-1.5 py-0.5 rounded-sm border text-[9px] font-semibold ${rowStatusBadge(
                          row.status
                        )}`}
                      >
                        {row.status}
                      </span>
                    </td>
                    {columns.map((col) => {
                      const val = row.data[col];
                      const isMod = modSet.has(col);
                      const isFlag = flagSet.has(col);
                      return (
                        <td
                          key={col}
                          className={`px-3 py-1.5 whitespace-nowrap border-r border-border-subtle ${
                            isFlag
                              ? 'bg-fraud/15 text-fraud font-semibold'
                              : isMod
                                ? 'bg-cyan/15 text-cyan font-semibold'
                                : 'text-text-primary'
                          } ${isRemoved && isRaw ? 'line-through' : ''}`}
                        >
                          {val === null || val === undefined || val === '' ? (
                            <span className="italic text-text-muted">NULL</span>
                          ) : (
                            String(val)
                          )}
                        </td>
                      );
                    })}
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
    </div>
  );

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <PageHeader
        eyebrow="Phase 15 // Dataset Studio"
        title="Dataset Intelligence, Cleaning & Export"
        description="Upload UPI CSVs into isolated workspace sessions, inspect detected schemas and missing/invalid cells without silent fabrication, review before/after data, and export cleaned CSVs."
        actions={
          <div className="flex flex-wrap items-center gap-2.5">
            {stageStatusBadge()}
            {!isViewer && (
              <Button
                variant={datasetData ? 'secondary' : 'primary'}
                size="sm"
                loading={uploading}
                loadingText={
                  workflowStage === 'uploading' ? 'Uploading CSV...' : 'Processing Audit...'
                }
                leftIcon={<Upload className="w-3.5 h-3.5" aria-hidden="true" />}
                onClick={() => fileInputRef.current?.click()}
              >
                {datasetData ? 'Upload Another CSV' : 'Upload CSV Dataset'}
              </Button>
            )}
            {datasetData && (
              <Button
                variant="primary"
                size="sm"
                loading={downloading}
                loadingText="Preparing CSV..."
                leftIcon={<Download className="w-3.5 h-3.5" aria-hidden="true" />}
                onClick={handleDownloadCleaned}
              >
                Download Cleaned Dataset
              </Button>
            )}
          </div>
        }
      />

      <input
        ref={fileInputRef}
        type="file"
        accept=".csv"
        onChange={handleFileSelected}
        className="hidden"
        aria-label="Upload CSV dataset file"
      />

      {/* Workflow Stage Stepper */}
      <div
        className="aml-panel px-4 py-3 grid grid-cols-2 lg:grid-cols-4 gap-2 text-xs font-mono"
        aria-label="Dataset workflow status"
      >
        {WORKFLOW_STEPS.map((step, idx) => {
          const stageIndex =
            workflowStage === 'initial'
              ? 0
              : workflowStage === 'uploading' || workflowStage === 'processing'
                ? 1
                : workflowStage === 'complete'
                  ? 2
                  : workflowStage === 'downloaded'
                    ? 3
                    : -1;
          const isActive = idx === stageIndex;
          const isCompleted = stageIndex > idx;
          return (
            <div
              key={step.key}
              className={`px-3 py-2 rounded-sm border flex items-center gap-2 ${
                workflowStage === 'failed' && idx === 1
                  ? 'border-fraud/45 bg-fraud/10 text-fraud'
                  : isActive
                    ? 'border-teal bg-teal/15 text-teal font-semibold'
                    : isCompleted
                      ? 'border-teal/35 bg-surface-elevated text-text-primary'
                      : 'border-border-subtle bg-sidebar/50 text-text-secondary'
              }`}
            >
              <CheckCircle2
                className={`w-3.5 h-3.5 shrink-0 ${
                  isCompleted || isActive ? 'opacity-100' : 'opacity-35'
                }`}
                aria-hidden="true"
              />
              <span className="truncate text-[11px]">{step.label}</span>
            </div>
          );
        })}
      </div>

      {/* Saved Workspace Sessions Bar (if any exist) */}
      {sessions.length > 0 && (
        <div className="aml-panel px-4 py-3 flex flex-col sm:flex-row sm:items-center justify-between gap-2 text-xs">
          <div className="flex items-center gap-2 text-text-secondary font-mono">
            <FolderClock className="w-4 h-4 text-cyan shrink-0" aria-hidden="true" />
            <span>Saved Isolated Sessions ({sessions.length}):</span>
          </div>
          <div className="flex items-center gap-2">
            <select
              aria-label="Load saved dataset session"
              value={datasetData?.overview.session_id || ''}
              onChange={(e) => handleOpenSavedSession(e.target.value)}
              className="aml-input font-mono max-w-xs"
            >
              <option value="">Select an existing dataset session...</option>
              {sessions.map((s) => (
                <option key={s.session_id} value={s.session_id}>
                  {s.dataset_name} ({s.cleaned_rows} rows · {s.detected_schema})
                </option>
              ))}
            </select>
          </div>
        </div>
      )}

      {error && (
        <ErrorBanner
          message={error}
          onDismiss={() => {
            setError(null);
            if (!datasetData) setWorkflowStage('initial');
          }}
        />
      )}

      {/* Upload Dropzone / Loading Skeleton / Loaded Audit View */}
      {uploading ? (
        <div className="space-y-4">
          <SkeletonCard lines={3} />
          <SkeletonTable rows={5} columns={5} />
        </div>
      ) : !datasetData ? (
        <div className="space-y-5">
          {!isViewer ? (
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="w-full border-2 border-dashed border-border hover:border-teal bg-surface rounded-md p-12 text-center cursor-pointer transition-colors space-y-3"
            >
              <div className="w-12 h-12 rounded-sm bg-surface-elevated border border-border flex items-center justify-center mx-auto text-teal">
                <Upload className="w-6 h-6" aria-hidden="true" />
              </div>
              <h3 className="font-heading text-sm font-semibold text-text-primary flex items-center justify-center gap-2">
                <FileSpreadsheet className="w-4 h-4 text-teal" aria-hidden="true" />
                Select or Drop a UPI Transaction CSV File
              </h3>
              <p className="text-xs text-text-secondary max-w-xl mx-auto leading-relaxed">
                Supports CSV uploads up to 50 MB in an isolated workspace session. Frozen benchmark datasets and ML production artifacts are never altered.
              </p>
            </button>
          ) : (
            <EmptyState
              title="No Dataset Session Selected"
              message="Viewer accounts have read-only access to saved workspace sessions above."
            />
          )}

          {/* Supported Schema Pipelines Separation */}
          <SectionCard
            eyebrow="Schema Isolation Policy"
            title="Three Strictly Isolated Preprocessing Pipelines"
            description="Dataset Studio detects your dataset schema fingerprint automatically and never mixes pipelines or fabricates missing transaction telemetry."
          >
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
              <div className="p-4 rounded-sm bg-surface-elevated border border-border space-y-1.5">
                <Badge variant="RESOLVED" label="synthetic_2026_47_features" />
                <h4 className="font-semibold text-text-primary pt-1">
                  Original 47-Feature Schema
                </h4>
                <p className="text-[11px] text-text-secondary leading-relaxed">
                  Matches canonical 47 raw features used by production LightGBM/CatBoost models; preserves timestamps, VPAs, and human-readable units.
                </p>
              </div>
              <div className="p-4 rounded-sm bg-surface-elevated border border-border space-y-1.5">
                <Badge variant="UNDER_REVIEW" label="custom_80k_20k_38_columns" />
                <h4 className="font-semibold text-text-primary pt-1">
                  Custom 38-Column Schema
                </h4>
                <p className="text-[11px] text-text-secondary leading-relaxed">
                  Recognizes custom UPI bank/device datasets, validates binary fraud targets, and quarantines leakage metadata before lab training.
                </p>
              </div>
              <div className="p-4 rounded-sm bg-surface-elevated border border-border space-y-1.5">
                <Badge variant="MEDIUM" label="generic_csv" />
                <h4 className="font-semibold text-text-primary pt-1">Generic CSV Datasets</h4>
                <p className="text-[11px] text-text-secondary leading-relaxed">
                  Sanitizes whitespace, removes 100%-identical duplicate rows, flags missing critical fields, and supports exploratory anomaly detection.
                </p>
              </div>
            </div>
          </SectionCard>
        </div>
      ) : (
        <div className="space-y-6">
          {/* Integrity Notice */}
          <div className="rounded-sm border border-cyan/35 bg-cyan/10 p-3.5 text-xs flex items-start gap-3">
            <Info className="w-4 h-4 text-cyan shrink-0 mt-0.5" aria-hidden="true" />
            <div className="text-[11px] text-text-secondary leading-relaxed">
              <strong className="text-text-primary">
                Human-Readable Cleaned Output vs. Model Matrices:
              </strong>{' '}
              Cleaned exports preserve original column names and real-world units without scaling or fabricating missing numeric fields. Target and leakage-prone audit columns (<code className="text-amber">Fraud_Label</code>, <code className="text-amber">Fraud_Type</code>, etc.) remain inspectable here and are quarantined automatically in Supervised/Unsupervised Labs.
            </div>
          </div>

          {datasetData.validation_warnings.length > 0 && (
            <div className="rounded-sm border border-amber/40 bg-amber/10 p-4 space-y-1.5">
              <div className="flex items-center gap-2 font-mono text-xs font-semibold text-amber">
                <AlertTriangle className="w-4 h-4 shrink-0" aria-hidden="true" />
                Data Integrity Audit Alerts (No Values Fabricated)
              </div>
              <ul className="list-disc list-inside text-xs text-text-primary/90 space-y-1">
                {datasetData.validation_warnings.map((w, i) => (
                  <li key={i}>{w}</li>
                ))}
              </ul>
            </div>
          )}

          {/* Overview KPIs */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
            <StatCard
              title="Dataset File"
              value={datasetData.overview.dataset_name}
              subtitle={`${(datasetData.overview.file_size_bytes / 1024).toFixed(1)} KB · Session ${datasetData.overview.session_id.slice(0, 12)}`}
              accent="teal"
            />
            <StatCard
              title="Rows (Original → Cleaned)"
              value={`${datasetData.overview.raw_rows.toLocaleString()} → ${datasetData.overview.cleaned_rows.toLocaleString()}`}
              subtitle={`${datasetData.overview.raw_columns} raw · ${datasetData.overview.cleaned_columns} clean cols`}
              accent="cyan"
            />
            <StatCard
              title="Duplicates Removed"
              value={datasetData.overview.exact_duplicates_removed}
              subtitle={`${datasetData.overview.duplicate_id_conflicts} conflicting ID(s) flagged`}
              accent={datasetData.overview.exact_duplicates_removed > 0 ? 'amber' : 'teal'}
            />
            <StatCard
              title="Missing & Invalid Cells"
              value={`${datasetData.overview.total_missing_before} → ${datasetData.overview.total_missing_after}`}
              subtitle={`${datasetData.overview.structural_nulls_count} structural · ${datasetData.overview.critical_missing_count} critical flagged`}
              accent={datasetData.overview.critical_missing_count > 0 ? 'red' : 'teal'}
            />
            <StatCard
              title="Cells Standardized"
              value={datasetData.overview.total_cells_modified}
              subtitle={
                datasetData.overview.chronological_timestamps === true
                  ? 'Timestamps chronological'
                  : datasetData.overview.chronological_timestamps === false
                    ? 'Non-monotonic timestamps'
                    : 'No timestamp column'
              }
              accent="cyan"
            />
          </div>

          {/* Schema Fingerprint & Target Validation */}
          <SectionCard
            eyebrow="Schema Fingerprint & Pipeline Isolation"
            title={datasetData.schema_classification.schema_label}
            actions={
              <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
                <Badge
                  variant="UNDER_REVIEW"
                  label={`${datasetData.schema_classification.detected_schema} (${datasetData.schema_classification.schema_match_pct}%)`}
                />
                <Badge
                  variant={
                    datasetData.schema_classification.recommended_learning_mode === 'supervised'
                      ? 'RESOLVED'
                      : 'MEDIUM'
                  }
                  label={`Mode: ${datasetData.schema_classification.recommended_learning_mode}`}
                />
              </div>
            }
          >
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-4 text-xs">
              <div className="p-3.5 rounded-sm bg-surface-elevated border border-border space-y-2">
                <span className="font-mono text-[10px] text-text-secondary uppercase block">
                  Target Label Validation
                </span>
                <div className="font-mono font-semibold text-text-primary">
                  {datasetData.schema_classification.detected_target_column || 'None Detected'}{' '}
                  <span className="text-[10px] text-teal">
                    ({datasetData.schema_classification.target_validation_status})
                  </span>
                </div>
                <p className="text-[11px] text-text-secondary">
                  {datasetData.schema_classification.target_validation_reason}
                </p>
                {!isViewer && (
                  <div className="flex flex-wrap gap-2 pt-1">
                    {datasetData.schema_classification.target_validation_status ===
                      'VALID_BINARY_SUPERVISED' && (
                      <Button
                        size="sm"
                        variant="primary"
                        rightIcon={<ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />}
                        onClick={() =>
                          navigate(
                            `/supervised?dataset_ref=${encodeURIComponent(
                              `session:${datasetData.overview.session_id}`
                            )}&target=${encodeURIComponent(
                              datasetData.schema_classification.detected_target_column || ''
                            )}`
                          )
                        }
                      >
                        Train Supervised
                      </Button>
                    )}
                    <Button
                      size="sm"
                      variant="secondary"
                      rightIcon={<ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />}
                      onClick={() =>
                        navigate(
                          `/unsupervised?dataset_ref=${encodeURIComponent(
                            `session:${datasetData.overview.session_id}`
                          )}`
                        )
                      }
                    >
                      Unsupervised Lab
                    </Button>
                  </div>
                )}
              </div>

              <div className="p-3.5 rounded-sm bg-surface-elevated border border-border space-y-1.5">
                <span className="font-mono text-[10px] text-amber uppercase block">
                  Quarantined Columns ({datasetData.schema_classification.quarantined_columns.length})
                </span>
                <div className="flex flex-wrap gap-1 max-h-24 overflow-y-auto">
                  {datasetData.schema_classification.quarantined_columns.map((c) => (
                    <span
                      key={c}
                      className="px-1.5 py-0.5 rounded-sm bg-amber/10 border border-amber/30 text-amber font-mono text-[10px]"
                    >
                      {c}
                    </span>
                  ))}
                  {datasetData.schema_classification.quarantined_columns.length === 0 && (
                    <span className="text-[11px] text-text-muted">None quarantined</span>
                  )}
                </div>
              </div>

              <div className="p-3.5 rounded-sm bg-surface-elevated border border-border space-y-1.5">
                <span className="font-mono text-[10px] text-teal uppercase block">
                  Eligible Feature Columns ({datasetData.schema_classification.ml_input_columns.length})
                </span>
                <div className="flex flex-wrap gap-1 max-h-24 overflow-y-auto">
                  {datasetData.schema_classification.ml_input_columns.slice(0, 16).map((c) => (
                    <span
                      key={c}
                      className="px-1.5 py-0.5 rounded-sm bg-teal/10 border border-teal/30 text-teal font-mono text-[10px]"
                    >
                      {c}
                    </span>
                  ))}
                  {datasetData.schema_classification.ml_input_columns.length > 16 && (
                    <span className="text-[10px] font-mono text-text-secondary px-1">
                      +{datasetData.schema_classification.ml_input_columns.length - 16} more
                    </span>
                  )}
                </div>
              </div>
            </div>
          </SectionCard>

          {/* Cleaning Operations Log */}
          <SectionCard
            eyebrow="Transparent Cleaning Audit Trail"
            title="Cleaning & Validation Operations Executed"
            actions={
              <span className="font-mono text-[10px] text-text-secondary">
                {datasetData.cleaning_operations.length} Checks Logged
              </span>
            }
          >
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
              {datasetData.cleaning_operations.map((op) => (
                <div
                  key={op.operation_code}
                  className="p-3.5 rounded-sm bg-surface-elevated border border-border flex flex-col justify-between gap-2"
                >
                  <div>
                    <div className="flex items-center justify-between gap-2 mb-1">
                      <span className="font-mono text-[10px] font-semibold text-text-primary">
                        {op.title}
                      </span>
                      <span
                        className={`px-1.5 py-0.5 rounded-sm border font-mono text-[9px] font-bold shrink-0 ${severityStyle(
                          op.severity
                        )}`}
                      >
                        {op.severity}
                      </span>
                    </div>
                    <p className="text-[11px] text-text-secondary leading-snug">{op.description}</p>
                  </div>
                  <div className="pt-2 border-t border-border-subtle flex items-center justify-between font-mono text-[10px]">
                    <span className="text-text-secondary">Records / Cells Affected</span>
                    <span className="text-text-primary font-bold tabular-nums">
                      {op.records_affected.toLocaleString()}
                    </span>
                  </div>
                </div>
              ))}
            </div>
          </SectionCard>

          {/* Preview Controls */}
          <div className="aml-panel p-4 flex flex-col xl:flex-row xl:items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-1.5 font-mono text-xs">
              {(
                [
                  { id: 'side_by_side', label: 'Side-by-Side (Raw vs Cleaned)', icon: Columns },
                  { id: 'cleaned_only', label: 'Cleaned Dataset Preview', icon: CheckCircle2 },
                  { id: 'raw_only', label: 'Raw Dataset Preview', icon: Database },
                  { id: 'column_stats', label: 'Before/After Column Stats', icon: ShieldCheck },
                ] as const
              ).map((tab) => {
                const Icon = tab.icon;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setActiveTab(tab.id)}
                    className={`min-h-[34px] inline-flex items-center gap-1.5 px-3 py-1.5 rounded-sm transition-colors ${
                      activeTab === tab.id
                        ? 'bg-teal text-canvas font-semibold'
                        : 'bg-surface-elevated text-text-secondary hover:text-text-primary'
                    }`}
                  >
                    <Icon className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                    <span>{tab.label}</span>
                  </button>
                );
              })}
            </div>

            {activeTab !== 'column_stats' && preview && (
              <div className="flex flex-wrap items-center gap-2.5 font-mono text-[11px]">
                <div className="flex items-center gap-1.5">
                  <Filter className="w-3.5 h-3.5 text-cyan shrink-0" aria-hidden="true" />
                  <select
                    aria-label="Row filter mode"
                    value={filterMode}
                    onChange={(e) => handleFilterChange(e.target.value as FilterMode)}
                    className="rounded-sm border border-border bg-surface-elevated px-2.5 py-1.5 text-text-primary"
                  >
                    <option value="all">All Rows ({datasetData.overview.raw_rows})</option>
                    <option value="modified_only">Modified / Deduped Only</option>
                    <option value="flagged_only">Flagged Anomalies Only</option>
                  </select>
                </div>

                <select
                  aria-label="Rows per page"
                  value={pageSize}
                  onChange={(e) => handlePageSizeChange(Number(e.target.value))}
                  className="rounded-sm border border-border bg-surface-elevated px-2.5 py-1.5 text-text-primary"
                >
                  <option value={25}>25 / page</option>
                  <option value={50}>50 / page</option>
                  <option value={100}>100 / page</option>
                </select>
              </div>
            )}
          </div>

          {activeTab !== 'column_stats' && (
            <div className="flex flex-wrap items-center gap-4 text-[11px] font-mono text-text-secondary px-1">
              <span className="flex items-center gap-1.5">
                <span className="w-3 h-3 rounded-sm bg-cyan/30 border border-cyan" />
                Cyan Cell = Whitespace / Null / Timestamp Standardized
              </span>
              <span className="flex items-center gap-1.5">
                <span className="w-3 h-3 rounded-sm bg-fraud/30 border border-fraud" />
                Red Cell = Critical Missing / Conflict / Invalid Type Flagged
              </span>
            </div>
          )}

          {/* Tab Content */}
          {activeTab === 'column_stats' ? (
            <SectionCard
              noPadding
              eyebrow="Column Profiling"
              title={`Before vs. After Column Statistics (${datasetData.column_stats.length} Columns)`}
            >
              <div className="overflow-x-auto max-h-[500px]">
                <table className="w-full text-[11px] text-left font-mono">
                  <thead className="aml-table-head sticky top-0">
                    <tr>
                      <th scope="col" className="px-3 py-2.5">Column</th>
                      <th scope="col" className="px-3 py-2.5">Role</th>
                      <th scope="col" className="px-3 py-2.5">Type (Raw → Clean)</th>
                      <th scope="col" className="px-3 py-2.5 text-right">Nulls (Before → After)</th>
                      <th scope="col" className="px-3 py-2.5 text-right">Unique (Before → After)</th>
                      <th scope="col" className="px-3 py-2.5">Min / Max / Mean (Cleaned)</th>
                      <th scope="col" className="px-3 py-2.5">Samples</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border-subtle">
                    {datasetData.column_stats.map((cs) => (
                      <tr key={cs.column_name} className="aml-table-row">
                        <td className="px-3 py-2 font-semibold text-text-primary">
                          {cs.column_name}
                        </td>
                        <td className="px-3 py-2">
                          <span
                            className={`px-1.5 py-0.5 rounded-sm border text-[9px] uppercase ${roleBadgeStyle(
                              cs.semantic_role
                            )}`}
                          >
                            {cs.semantic_role}
                          </span>
                        </td>
                        <td className="px-3 py-2 text-cyan">
                          {cs.raw_dtype} → {cs.cleaned_dtype}
                        </td>
                        <td
                          className={`px-3 py-2 text-right tabular-nums ${
                            cs.missing_after > 0 ? 'text-amber' : 'text-teal'
                          }`}
                        >
                          {cs.missing_before} → {cs.missing_after}
                        </td>
                        <td className="px-3 py-2 text-right text-text-primary tabular-nums">
                          {cs.unique_before} → {cs.unique_after}
                        </td>
                        <td className="px-3 py-2 text-text-secondary">
                          {cs.min_after !== null && cs.min_after !== undefined
                            ? `${cs.min_after} / ${cs.max_after} / μ=${cs.mean_after}`
                            : 'Categorical / Text'}
                        </td>
                        <td className="px-3 py-2 text-text-secondary max-w-[240px] truncate">
                          {cs.sample_values.join(', ')}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </SectionCard>
          ) : previewLoading || !preview ? (
            <SkeletonTable rows={6} columns={6} />
          ) : (
            <div className="space-y-4">
              {activeTab === 'side_by_side' ? (
                <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
                  {renderDataTable(
                    'Raw Dataset Preview',
                    preview.raw_rows,
                    preview.columns,
                    preview.column_dtypes,
                    true
                  )}
                  {renderDataTable(
                    'Cleaned Dataset Preview',
                    preview.cleaned_rows,
                    preview.columns,
                    preview.column_dtypes,
                    false
                  )}
                </div>
              ) : activeTab === 'cleaned_only' ? (
                renderDataTable(
                  'Cleaned Dataset Preview',
                  preview.cleaned_rows,
                  preview.columns,
                  preview.column_dtypes,
                  false
                )
              ) : (
                renderDataTable(
                  'Raw Dataset Preview',
                  preview.raw_rows,
                  preview.columns,
                  preview.column_dtypes,
                  true
                )
              )}

              <div className="aml-panel overflow-hidden">
                <Pagination
                  currentPage={preview.page}
                  totalPages={preview.total_pages}
                  onPageChange={(nextPage) => fetchPreviewPage(nextPage)}
                />
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
