import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import {
  AlertTriangle,
  ArrowUpDown,
  BarChart3,
  BookOpen,
  CheckCircle2,
  Cpu,
  Download,
  Eye,
  FileSpreadsheet,
  History,
  Info,
  Lock,
  Play,
  Radar,
  RefreshCw,
  Search,
  ShieldAlert,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts';
import { extractErrorMessage } from '../services/api';
import { unsupervisedService } from '../services/unsupervisedService';
import type {
  AnomalyTransactionItem,
  UnsupervisedCatalogResponse,
  UnsupervisedDatasetInspectResponse,
  UnsupervisedRunResult,
  UnsupervisedRunStatusResponse,
  UnsupervisedRunSummaryItem,
} from '../types/api';
import { Badge } from '../components/common/Badge';
import { Button } from '../components/common/Button';
import { DataTable, type DataTableColumn } from '../components/common/DataTable';
import { EmptyState } from '../components/common/EmptyState';
import { ErrorBanner } from '../components/common/ErrorBanner';
import { PageHeader } from '../components/common/PageHeader';
import { Pagination } from '../components/common/Pagination';
import { SectionCard } from '../components/common/SectionCard';
import { SkeletonCard, SkeletonMetricCard } from '../components/common/Skeleton';
import { StatCard } from '../components/common/StatCard';
import { useToast } from '../components/common/ToastProvider';

const TABLE_PAGE_SIZE = 15;

export const UnsupervisedLab: React.FC = () => {
  const navigate = useNavigate();
  const toast = useToast();
  const [searchParams] = useSearchParams();

  const [catalog, setCatalog] = useState<UnsupervisedCatalogResponse | null>(null);
  const [selectedDatasetRef, setSelectedDatasetRef] = useState<string>('');
  const [inspection, setInspection] = useState<UnsupervisedDatasetInspectResponse | null>(null);
  const [selectedFeatures, setSelectedFeatures] = useState<string[]>([]);
  const [featureSearch, setFeatureSearch] = useState<string>('');

  // Algorithm & Parameter State (Strictly matches backend supported engines)
  const [algoId, setAlgoId] = useState<string>('local_outlier_factor');
  const [contamination, setContamination] = useState<number>(0.05);
  const [maxRows, setMaxRows] = useState<number>(3000);
  const [scalerType, setScalerType] = useState<'robust' | 'standard'>('robust');
  const [nNeighbors, setNNeighbors] = useState<number>(20);
  const [dbscanMinSamples, setDbscanMinSamples] = useState<number>(6);
  const [includePostHoc, setIncludePostHoc] = useState<boolean>(true);

  // Run & Status State
  const [loadingCatalog, setLoadingCatalog] = useState<boolean>(true);
  const [loadingInspect, setLoadingInspect] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [activeRun, setActiveRun] = useState<UnsupervisedRunStatusResponse | null>(null);
  const [completedResult, setCompletedResult] = useState<UnsupervisedRunResult | null>(null);
  const [pastRuns, setPastRuns] = useState<UnsupervisedRunSummaryItem[]>([]);

  // Outlier Exploration State
  const [filterMode, setFilterMode] = useState<'anomalies_only' | 'all' | 'normal_only'>(
    'anomalies_only'
  );
  const [sortBy, setSortBy] = useState<'score_desc' | 'score_asc' | 'row_asc'>('score_desc');
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [tablePage, setTablePage] = useState<number>(1);
  const [selectedTransaction, setSelectedTransaction] = useState<AnomalyTransactionItem | null>(
    null
  );
  const [exporting, setExporting] = useState<boolean>(false);
  const [showColumnStats, setShowColumnStats] = useState<boolean>(false);

  const pollTimerRef = useRef<number | null>(null);

  const clearPollTimer = () => {
    if (pollTimerRef.current !== null) {
      window.clearTimeout(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  };

  useEffect(() => {
    return () => clearPollTimer();
  }, []);

  const loadRunsHistory = useCallback(async () => {
    try {
      const res = await unsupervisedService.listRuns();
      setPastRuns(res.runs);
    } catch {
      // Ignore empty archive
    }
  }, []);

  useEffect(() => {
    const init = async () => {
      try {
        setLoadingCatalog(true);
        const [cat, runsRes] = await Promise.all([
          unsupervisedService.getCatalog(),
          unsupervisedService.listRuns(),
        ]);
        setCatalog(cat);
        setPastRuns(runsRes.runs);

        const paramRef = searchParams.get('dataset_ref');
        const matchedRef =
          paramRef && cat.datasets.some((d) => d.dataset_ref === paramRef)
            ? paramRef
            : cat.datasets.find((d) => !d.has_binary_label)?.dataset_ref ||
              cat.datasets[0]?.dataset_ref ||
              '';
        if (matchedRef) {
          setSelectedDatasetRef(matchedRef);
        }
      } catch (err: unknown) {
        setError(extractErrorMessage(err));
      } finally {
        setLoadingCatalog(false);
      }
    };
    init();
  }, [searchParams]);

  useEffect(() => {
    if (!selectedDatasetRef) return;
    let cancelled = false;
    const inspect = async () => {
      try {
        setLoadingInspect(true);
        setInspection(null);
        setSelectedFeatures([]);
        setError(null);
        const res = await unsupervisedService.inspectDataset(selectedDatasetRef);
        if (!cancelled) {
          setInspection(res);
          setSelectedFeatures(res.allowed_feature_columns);
        }
      } catch (err: unknown) {
        if (!cancelled) {
          setInspection(null);
          setSelectedFeatures([]);
          setError(extractErrorMessage(err));
        }
      } finally {
        if (!cancelled) {
          setLoadingInspect(false);
        }
      }
    };
    inspect();
    return () => {
      cancelled = true;
    };
  }, [selectedDatasetRef]);

  const toggleFeature = (col: string) => {
    setSelectedFeatures((prev) =>
      prev.includes(col) ? prev.filter((c) => c !== col) : [...prev, col]
    );
  };

  const pollRunUntilDone = (runId: string) => {
    clearPollTimer();
    const tick = async () => {
      try {
        const st = await unsupervisedService.getRunStatus(runId);
        setActiveRun(st);
        if (st.status === 'completed' && st.result) {
          setCompletedResult(st.result);
          setSelectedTransaction(st.result.transactions[0] || null);
          setTablePage(1);
          toast.success(
            `Outlier scan finished: flagged ${st.result.anomaly_count} statistical anomalies.`
          );
          loadRunsHistory();
          return;
        }
        if (st.status === 'failed') {
          const msg = st.error_message || 'Unsupervised anomaly analysis failed.';
          setError(msg);
          toast.error(msg);
          return;
        }
        pollTimerRef.current = window.setTimeout(tick, 600);
      } catch (err: unknown) {
        const msg = extractErrorMessage(err);
        setError(msg);
        toast.error(msg);
      }
    };
    pollTimerRef.current = window.setTimeout(tick, 400);
  };

  const handleRunAnalysis = async () => {
    if (!selectedDatasetRef) {
      setError('Select a dataset first.');
      return;
    }
    if (selectedFeatures.length === 0) {
      setError('Select at least one label-free feature column for outlier fitting.');
      return;
    }

    try {
      setError(null);
      setCompletedResult(null);
      setSelectedTransaction(null);
      const st = await unsupervisedService.startAnalysis({
        dataset_ref: selectedDatasetRef,
        algo_id: algoId,
        selected_features: selectedFeatures,
        contamination,
        max_rows: maxRows,
        scaler_type: scalerType,
        n_neighbors: nNeighbors,
        dbscan_min_samples: dbscanMinSamples,
        include_post_hoc_evaluation: includePostHoc,
      });
      setActiveRun(st);
      toast.info(`Started label-free anomaly run ${st.run_id}`);
      pollRunUntilDone(st.run_id);
    } catch (err: unknown) {
      const msg = extractErrorMessage(err);
      setError(msg);
      toast.error(msg);
    }
  };

  const handleLoadPastRun = async (runId: string) => {
    try {
      setError(null);
      const st = await unsupervisedService.getRunStatus(runId);
      setActiveRun(st);
      if (st.result) {
        setCompletedResult(st.result);
        setSelectedTransaction(st.result.transactions[0] || null);
        setTablePage(1);
        toast.info(`Loaded anomaly run ${runId}`);
      }
    } catch (err: unknown) {
      setError(extractErrorMessage(err));
    }
  };

  const handleExportCsv = async () => {
    if (!completedResult) return;
    try {
      setExporting(true);
      await unsupervisedService.exportCsv(completedResult.run_id);
      toast.success(`Exported ${completedResult.run_id}_anomaly_results.csv`);
    } catch (err: unknown) {
      const msg = extractErrorMessage(err);
      setError(msg);
      toast.error(msg);
    } finally {
      setExporting(false);
    }
  };

  const filteredAllowedFeatures = useMemo(() => {
    const all = inspection?.allowed_feature_columns || [];
    const q = featureSearch.trim().toLowerCase();
    if (!q) return all;
    return all.filter((c) => c.toLowerCase().includes(q));
  }, [inspection, featureSearch]);

  const filteredTransactions = useMemo(() => {
    if (!completedResult) return [];
    let list = [...completedResult.transactions];
    if (filterMode === 'anomalies_only') {
      list = list.filter((t) => t.is_anomaly);
    } else if (filterMode === 'normal_only') {
      list = list.filter((t) => !t.is_anomaly);
    }
    if (searchQuery.trim()) {
      const q = searchQuery.trim().toLowerCase();
      list = list.filter(
        (t) =>
          t.transaction_id.toLowerCase().includes(q) ||
          t.primary_reason.toLowerCase().includes(q) ||
          (t.sender_id || '').toLowerCase().includes(q)
      );
    }
    if (sortBy === 'score_desc') {
      list.sort((a, b) => b.anomaly_score - a.anomaly_score);
    } else if (sortBy === 'score_asc') {
      list.sort((a, b) => a.anomaly_score - b.anomaly_score);
    } else {
      list.sort((a, b) => a.row_number - b.row_number);
    }
    return list;
  }, [completedResult, filterMode, sortBy, searchQuery]);

  const totalPages = Math.max(1, Math.ceil(filteredTransactions.length / TABLE_PAGE_SIZE));
  const safeTablePage = Math.min(tablePage, totalPages);
  const pagedTransactions = filteredTransactions.slice(
    (safeTablePage - 1) * TABLE_PAGE_SIZE,
    safeTablePage * TABLE_PAGE_SIZE
  );

  const scatterNormal = useMemo(
    () => (completedResult?.scatter_points || []).filter((p) => !p.is_anomaly),
    [completedResult]
  );
  const scatterAnomalies = useMemo(
    () => (completedResult?.scatter_points || []).filter((p) => p.is_anomaly),
    [completedResult]
  );

  const isRunning =
    activeRun !== null && (activeRun.status === 'queued' || activeRun.status === 'running');

  const outlierColumns: DataTableColumn<AnomalyTransactionItem>[] = [
    {
      key: 'row',
      header: 'Tx / Row',
      render: (t) => (
        <div className="font-mono">
          <div className="font-semibold text-text-primary">{t.transaction_id}</div>
          <div className="text-[10px] text-text-secondary">Row #{t.row_number}</div>
        </div>
      ),
    },
    {
      key: 'status',
      header: 'Outlier Flag',
      render: (t) => (
        <Badge
          variant={t.is_anomaly ? 'FRAUD' : 'GENUINE'}
          label={t.is_anomaly ? 'ANOMALY' : 'TYPICAL'}
        />
      ),
    },
    {
      key: 'score',
      header: 'Anomaly Score',
      align: 'right',
      render: (t) => (
        <span className="font-mono font-bold text-text-primary tabular-nums whitespace-nowrap">
          {t.anomaly_score.toFixed(1)} / 100
        </span>
      ),
    },
    {
      key: 'reason',
      header: 'Primary Deviation Reason',
      render: (t) => (
        <span className="text-[11px] text-text-primary block max-w-xs truncate" title={t.primary_reason}>
          {t.primary_reason}
        </span>
      ),
    },
    {
      key: 'inspect',
      header: 'Inspect',
      align: 'right',
      render: (t) => (
        <Button
          size="sm"
          variant={selectedTransaction?.row_number === t.row_number ? 'primary' : 'secondary'}
          leftIcon={<Eye className="w-3 h-3" aria-hidden="true" />}
          onClick={(e) => {
            e.stopPropagation();
            setSelectedTransaction(t);
          }}
        >
          Details
        </Button>
      ),
    },
  ];

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Phase 15 // Step 4 — Label-Free Outlier Discovery"
        title="Unsupervised Learning Lab"
        description="Discover statistically unusual UPI transactions on unlabelled or labelled datasets without fitting on Fraud_Label, inspect multivariate feature deviations, and export anomaly scores."
        actions={
          <Button
            variant="secondary"
            size="sm"
            leftIcon={<FileSpreadsheet className="w-3.5 h-3.5 text-cyan" aria-hidden="true" />}
            onClick={() => navigate('/datasets')}
          >
            Upload CSV in Dataset Studio
          </Button>
        }
      />

      {/* Core Methodological Distinctions */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
        <div className="aml-panel p-4 flex items-start gap-2.5">
          <Radar className="w-4 h-4 text-cyan shrink-0 mt-0.5" aria-hidden="true" />
          <div>
            <h3 className="font-mono text-[11px] uppercase font-semibold text-cyan">
              1. Anomaly Score ≠ Fraud Probability
            </h3>
            <p className="text-text-secondary mt-1 leading-relaxed">
              Detectors learn density/geometry using <strong className="text-text-primary">zero fraud labels</strong>. The 0–100 score measures statistical isolation rarity, not calibrated fraud probability.
            </p>
          </div>
        </div>
        <div className="aml-panel p-4 flex items-start gap-2.5">
          <BookOpen className="w-4 h-4 text-teal shrink-0 mt-0.5" aria-hidden="true" />
          <div>
            <h3 className="font-mono text-[11px] uppercase font-semibold text-teal">
              2. Label Quarantine &amp; Flip Invariance
            </h3>
            <p className="text-text-secondary mt-1 leading-relaxed">
              <code>Fraud_Label</code> is strictly stripped from the feature matrix <code>X</code>. Flipping or removing labels produces identical unsupervised scores and rankings.
            </p>
          </div>
        </div>
        <div className="aml-panel p-4 flex items-start gap-2.5">
          <ShieldAlert className="w-4 h-4 text-fraud shrink-0 mt-0.5" aria-hidden="true" />
          <div>
            <h3 className="font-mono text-[11px] uppercase font-semibold text-fraud">
              3. Anomalies Require Investigation
            </h3>
            <p className="text-text-secondary mt-1 leading-relaxed">
              <strong className="text-text-primary">An anomaly is NOT automatically fraud.</strong> Genuine high-value bill payments or travel spikes frequently register as statistical outliers.
            </p>
          </div>
        </div>
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

      {loadingCatalog ? (
        <div className="space-y-4">
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
            {Array.from({ length: 4 }).map((_, i) => (
              <SkeletonMetricCard key={i} />
            ))}
          </div>
          <SkeletonCard lines={5} />
        </div>
      ) : (
        <>
          {/* Section 1: Dataset & Feature Matrix Configuration + Past Runs */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
            <SectionCard
              className="lg:col-span-8"
              eyebrow="Step 1 // Dataset & Label-Free Features"
              title="Select Dataset & Quarantined Feature Matrix"
              actions={
                inspection ? (
                  <Button
                    size="sm"
                    variant="secondary"
                    onClick={() => setShowColumnStats((s) => !s)}
                  >
                    {showColumnStats
                      ? 'Hide Column Stats'
                      : `Inspect ${inspection.total_columns} Columns`}
                  </Button>
                ) : undefined
              }
            >
              <div className="space-y-4">
                <div>
                  <label
                    htmlFor="unsup-dataset-select"
                    className="block text-[10px] font-mono uppercase text-text-secondary mb-1"
                  >
                    Dataset Source (Unlabelled &amp; Labelled Studio Sessions + Curated Data)
                  </label>
                  <select
                    id="unsup-dataset-select"
                    value={selectedDatasetRef}
                    onChange={(e) => setSelectedDatasetRef(e.target.value)}
                    className="aml-input font-mono"
                  >
                    {(catalog?.datasets || []).map((ds) => (
                      <option key={ds.dataset_ref} value={ds.dataset_ref}>
                        {ds.name} ({ds.rows.toLocaleString()} rows ·{' '}
                        {ds.has_binary_label
                          ? `label '${ds.detected_label_column}' excluded from fit`
                          : 'unlabelled'}
                        )
                      </option>
                    ))}
                  </select>
                </div>

                {loadingInspect ? (
                  <SkeletonCard lines={4} />
                ) : inspection ? (
                  <div className="space-y-4">
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                      <StatCard
                        title="Total Rows"
                        value={inspection.total_rows.toLocaleString()}
                        subtitle={`${inspection.total_columns} total columns`}
                        accent="cyan"
                      />
                      <StatCard
                        title="Missing Cells"
                        value={inspection.total_missing_cells.toLocaleString()}
                        subtitle="Median/mode in pipeline"
                        accent={inspection.total_missing_cells > 0 ? 'amber' : 'teal'}
                      />
                      <StatCard
                        title="Selected Features"
                        value={`${selectedFeatures.length} / ${inspection.allowed_feature_columns.length}`}
                        subtitle={`${inspection.quarantined_columns.length} quarantined`}
                        accent="teal"
                      />
                      <StatCard
                        title="Fit Labels Used"
                        value="ZERO LABELS"
                        subtitle={
                          inspection.has_binary_label
                            ? `'${inspection.detected_label_column}' stripped from X`
                            : 'Unlabelled dataset'
                        }
                        accent="amber"
                      />
                    </div>

                    {showColumnStats && (
                      <div className="rounded-sm border border-border bg-sidebar overflow-x-auto max-h-56">
                        <table className="w-full text-[11px] text-left font-mono">
                          <thead className="aml-table-head sticky top-0">
                            <tr>
                              <th scope="col" className="px-3 py-1.5">Column</th>
                              <th scope="col" className="px-3 py-1.5">Role</th>
                              <th scope="col" className="px-3 py-1.5">Type</th>
                              <th scope="col" className="px-3 py-1.5 text-right">Nulls</th>
                              <th scope="col" className="px-3 py-1.5 text-right">Unique</th>
                              <th scope="col" className="px-3 py-1.5">Mean / Std</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-border-subtle">
                            {inspection.columns.map((c) => (
                              <tr key={c.column_name} className="aml-table-row">
                                <td className="px-3 py-1.5 text-text-primary font-semibold">
                                  {c.column_name}
                                </td>
                                <td className="px-3 py-1.5 text-cyan">{c.role}</td>
                                <td className="px-3 py-1.5 text-text-secondary">{c.dtype_kind}</td>
                                <td className="px-3 py-1.5 text-right text-text-secondary tabular-nums">
                                  {c.missing_count}
                                </td>
                                <td className="px-3 py-1.5 text-right text-text-secondary tabular-nums">
                                  {c.unique_count}
                                </td>
                                <td className="px-3 py-1.5 text-text-secondary">
                                  {c.mean_value ? `${c.mean_value} / ${c.std_value}` : '—'}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}

                    <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                      <div className="rounded-sm border border-border bg-sidebar p-3 space-y-2">
                        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border pb-1.5">
                          <span className="font-mono text-[10px] uppercase text-cyan font-semibold">
                            Permitted Features (X)
                          </span>
                          <div className="flex gap-2 text-[10px] font-mono">
                            <button
                              type="button"
                              onClick={() =>
                                setSelectedFeatures(inspection.allowed_feature_columns)
                              }
                              className="text-cyan hover:underline"
                            >
                              Select All
                            </button>
                            <button
                              type="button"
                              onClick={() => setSelectedFeatures([])}
                              className="text-text-secondary hover:underline"
                            >
                              Clear
                            </button>
                          </div>
                        </div>

                        <div className="relative">
                          <Search
                            className="w-3.5 h-3.5 text-text-secondary absolute left-2.5 top-2.5 pointer-events-none"
                            aria-hidden="true"
                          />
                          <input
                            type="text"
                            placeholder="Filter feature columns..."
                            aria-label="Filter unsupervised feature columns"
                            value={featureSearch}
                            onChange={(e) => setFeatureSearch(e.target.value)}
                            className="aml-input pl-8 font-mono"
                          />
                        </div>

                        <div className="max-h-40 overflow-y-auto space-y-1 pr-1">
                          {filteredAllowedFeatures.map((col) => (
                            <label
                              key={col}
                              className="flex items-center gap-2 text-[11px] font-mono text-text-primary cursor-pointer hover:bg-surface px-1.5 py-0.5 rounded-sm"
                            >
                              <input
                                type="checkbox"
                                checked={selectedFeatures.includes(col)}
                                onChange={() => toggleFeature(col)}
                                className="accent-[#22B8CF]"
                              />
                              <span className="truncate">{col}</span>
                            </label>
                          ))}
                        </div>
                      </div>

                      <div className="rounded-sm border border-border bg-sidebar p-3 space-y-2">
                        <div className="border-b border-border pb-1.5">
                          <span className="font-mono text-[10px] uppercase text-amber font-semibold flex items-center gap-1">
                            <Lock className="w-3 h-3 shrink-0" aria-hidden="true" />
                            Quarantined Labels, Leakage &amp; IDs ({inspection.quarantined_columns.length})
                          </span>
                        </div>
                        <div className="max-h-52 overflow-y-auto space-y-1.5 pr-1">
                          {inspection.quarantined_columns.map((q) => (
                            <div
                              key={q.column_name}
                              className="text-[11px] bg-surface-elevated border border-border rounded-sm px-2.5 py-1.5"
                            >
                              <div className="font-mono font-semibold text-amber flex justify-between gap-2">
                                <span className="truncate">{q.column_name}</span>
                                <span className="text-[9px] uppercase text-text-secondary shrink-0">
                                  {q.role}
                                </span>
                              </div>
                              <div className="text-[10px] text-text-secondary">{q.reason}</div>
                            </div>
                          ))}
                        </div>
                      </div>
                    </div>
                  </div>
                ) : null}
              </div>
            </SectionCard>

            <SectionCard
              className="lg:col-span-4"
              eyebrow="Run Archive"
              title={`Recent Anomaly Scans (${pastRuns.length})`}
              actions={<History className="w-4 h-4 text-cyan" aria-hidden="true" />}
            >
              <div className="space-y-4">
                {pastRuns.length === 0 ? (
                  <EmptyState
                    title="No Anomaly Runs Yet"
                    message="Select a detector below and start label-free outlier scoring."
                  />
                ) : (
                  <div className="space-y-2 max-h-56 overflow-y-auto pr-1">
                    {pastRuns.slice(0, 8).map((r) => (
                      <button
                        key={r.run_id}
                        type="button"
                        onClick={() => handleLoadPastRun(r.run_id)}
                        className={`w-full text-left p-2.5 rounded-sm border transition-colors ${
                          completedResult?.run_id === r.run_id
                            ? 'border-cyan bg-cyan/12'
                            : 'border-border bg-surface-elevated hover:border-cyan'
                        }`}
                      >
                        <div className="flex items-center justify-between font-mono text-[10px]">
                          <span className="text-cyan font-semibold">{r.algo_name}</span>
                          <span className="text-fraud tabular-nums">
                            {r.anomaly_count} outliers ({r.anomaly_rate_pct}%)
                          </span>
                        </div>
                        <div className="text-[11px] text-text-primary truncate mt-0.5">
                          {r.dataset_name}
                        </div>
                        <div className="text-[10px] font-mono text-text-secondary mt-0.5 tabular-nums">
                          {r.rows_analyzed.toLocaleString()} rows analyzed
                        </div>
                      </button>
                    ))}
                  </div>
                )}

                {(catalog?.skipped_algorithms || []).length > 0 && (
                  <div className="p-3 rounded-sm bg-sidebar border border-amber/35 text-[10px] font-mono text-text-secondary space-y-1">
                    <div className="text-amber font-semibold uppercase flex items-center gap-1">
                      <Info className="w-3 h-3 shrink-0" aria-hidden="true" />
                      Runtime Compatibility Notice
                    </div>
                    {catalog?.skipped_algorithms.map((sk) => (
                      <p key={sk.algo_id} className="leading-snug">
                        <strong className="text-text-primary">{sk.display_name}:</strong>{' '}
                        {sk.reason}
                      </p>
                    ))}
                  </div>
                )}
              </div>
            </SectionCard>
          </div>

          {/* Section 2: Algorithm & Parameters */}
          <SectionCard
            eyebrow="Step 2 // Unsupervised Detector Configuration"
            title="Select Algorithm, Sensitivity & Scaling Parameters"
          >
            <div className="space-y-5">
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
                {(catalog?.algorithms || []).map((alg) => {
                  const active = algoId === alg.algo_id;
                  return (
                    <button
                      key={alg.algo_id}
                      type="button"
                      aria-pressed={active}
                      onClick={() => setAlgoId(alg.algo_id)}
                      className={`text-left p-3.5 rounded-sm border transition-colors space-y-1.5 ${
                        active
                          ? 'border-cyan bg-cyan/12'
                          : 'border-border bg-surface-elevated hover:border-cyan/50'
                      }`}
                    >
                      <div className="flex items-center gap-1.5 font-semibold text-xs text-text-primary">
                        <Cpu className="w-3.5 h-3.5 text-cyan shrink-0" aria-hidden="true" />
                        <span>{alg.display_name}</span>
                      </div>
                      <div className="font-mono text-[10px] text-teal">{alg.family}</div>
                      <p className="text-[11px] text-text-secondary leading-snug">
                        {alg.description}
                      </p>
                    </button>
                  );
                })}
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 text-xs items-end">
                <div>
                  <div className="flex justify-between font-mono text-[10px] text-text-secondary mb-1">
                    <span>CONTAMINATION / OUTLIER RATE</span>
                    <span className="text-cyan font-semibold tabular-nums">
                      {(contamination * 100).toFixed(1)}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.01}
                    max={0.2}
                    step={0.01}
                    aria-label="Contamination sensitivity slider"
                    value={contamination}
                    onChange={(e) => setContamination(parseFloat(e.target.value))}
                    className="w-full accent-[#22B8CF]"
                  />
                </div>

                <div>
                  <label
                    htmlFor="unsup-max-rows"
                    className="block text-[10px] font-mono uppercase text-text-secondary mb-1"
                  >
                    Analysis Row Cap
                  </label>
                  <select
                    id="unsup-max-rows"
                    value={maxRows}
                    onChange={(e) => setMaxRows(Number(e.target.value))}
                    className="aml-input font-mono"
                  >
                    <option value={1000}>1,000 rows (Instant)</option>
                    <option value={3000}>3,000 rows (Balanced)</option>
                    <option value={8000}>8,000 rows (Extended)</option>
                  </select>
                </div>

                <div>
                  <label
                    htmlFor="unsup-scaler"
                    className="block text-[10px] font-mono uppercase text-text-secondary mb-1"
                  >
                    Feature Scaler
                  </label>
                  <select
                    id="unsup-scaler"
                    value={scalerType}
                    onChange={(e) => setScalerType(e.target.value as 'robust' | 'standard')}
                    className="aml-input font-mono"
                  >
                    <option value="robust">RobustScaler (Median / IQR)</option>
                    <option value="standard">StandardScaler (Mean / Std)</option>
                  </select>
                </div>

                {algoId === 'local_outlier_factor' ? (
                  <div>
                    <label
                      htmlFor="unsup-lof-k"
                      className="block text-[10px] font-mono uppercase text-text-secondary mb-1"
                    >
                      LOF Neighbors (k)
                    </label>
                    <input
                      id="unsup-lof-k"
                      type="number"
                      min={3}
                      max={100}
                      value={nNeighbors}
                      onChange={(e) => setNNeighbors(parseInt(e.target.value, 10) || 20)}
                      className="aml-input font-mono"
                    />
                  </div>
                ) : algoId === 'dbscan' ? (
                  <div>
                    <label
                      htmlFor="unsup-dbscan-min"
                      className="block text-[10px] font-mono uppercase text-text-secondary mb-1"
                    >
                      DBSCAN Min Samples
                    </label>
                    <input
                      id="unsup-dbscan-min"
                      type="number"
                      min={3}
                      max={50}
                      value={dbscanMinSamples}
                      onChange={(e) => setDbscanMinSamples(parseInt(e.target.value, 10) || 6)}
                      className="aml-input font-mono"
                    />
                  </div>
                ) : (
                  <div className="text-[11px] font-mono text-text-secondary pb-2">
                    Fitted cleanly on selected label-free feature subset.
                  </div>
                )}
              </div>

              {inspection?.has_binary_label && (
                <label className="flex items-center gap-2.5 text-xs text-text-primary bg-surface-elevated border border-border rounded-sm p-3.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={includePostHoc}
                    onChange={(e) => setIncludePostHoc(e.target.checked)}
                    className="accent-[#22B8CF]"
                  />
                  <span>
                    Compute optional <strong>post-hoc</strong> diagnostic overlap with{' '}
                    <span className="font-mono text-amber">{inspection.detected_label_column}</span>{' '}
                    only after outlier fitting completes (never used for fitting, scaling, or scoring).
                  </span>
                </label>
              )}

              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pt-3 border-t border-border-subtle">
                <Button
                  variant="primary"
                  size="md"
                  loading={isRunning}
                  loadingText="Detecting Statistical Anomalies..."
                  disabled={!inspection || loadingInspect || selectedFeatures.length < 2}
                  leftIcon={
                    isRunning ? (
                      <RefreshCw className="w-4 h-4 animate-spin" aria-hidden="true" />
                    ) : (
                      <Play className="w-4 h-4" aria-hidden="true" />
                    )
                  }
                  onClick={handleRunAnalysis}
                >
                  Run Unsupervised Anomaly Analysis
                </Button>

                {activeRun && (
                  <div className="flex-1 max-w-xl space-y-1.5" role="status" aria-live="polite">
                    <div className="flex items-center justify-between font-mono text-[11px]">
                      <span className="text-text-primary">{activeRun.current_stage}</span>
                      <span className="text-cyan font-semibold tabular-nums">
                        {activeRun.progress_pct}%
                      </span>
                    </div>
                    <div className="w-full h-2 bg-sidebar rounded-sm overflow-hidden border border-border">
                      <div
                        className="h-full bg-cyan transition-all duration-300"
                        style={{ width: `${activeRun.progress_pct}%` }}
                      />
                    </div>
                  </div>
                )}
              </div>
            </div>
          </SectionCard>

          {/* Section 3: Scoring Results, PCA, Outlier Inspection & Export */}
          {completedResult && (
            <div className="space-y-6">
              <SectionCard
                eyebrow={`Run ${completedResult.run_id} // Label-Free Anomaly Output`}
                title={`${completedResult.algo_name} — ${completedResult.dataset_name}`}
                actions={
                  <Button
                    variant="primary"
                    size="sm"
                    loading={exporting}
                    loadingText="Exporting CSV..."
                    leftIcon={<Download className="w-3.5 h-3.5" aria-hidden="true" />}
                    onClick={handleExportCsv}
                  >
                    Export Anomaly Results CSV
                  </Button>
                }
              >
                <div className="space-y-4">
                  <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
                    <StatCard
                      title="Rows Analyzed"
                      value={completedResult.rows_analyzed.toLocaleString()}
                      subtitle={`${completedResult.selected_features.length} label-free features`}
                      accent="cyan"
                    />
                    <StatCard
                      title="Detected Outliers"
                      value={completedResult.anomaly_count.toLocaleString()}
                      subtitle={`${completedResult.anomaly_rate_pct}% flagged`}
                      accent="red"
                    />
                    <StatCard
                      title="Typical Baseline"
                      value={completedResult.normal_count.toLocaleString()}
                      subtitle="Within normal cluster"
                      accent="teal"
                    />
                    <StatCard
                      title="Mean Anomaly Score"
                      value={`${completedResult.mean_anomaly_score.toFixed(1)} / 100`}
                      subtitle={`Max: ${completedResult.max_anomaly_score.toFixed(1)} (not prob)`}
                      accent="amber"
                    />
                    <StatCard
                      title="Fit Labels Used"
                      value={completedResult.used_labels_during_fit ? 'YES' : 'NONE (0)'}
                      subtitle={`Runtime ${completedResult.runtime_sec.toFixed(2)}s`}
                      accent="teal"
                    />
                  </div>

                  <div className="p-3.5 rounded-sm bg-sidebar border border-border text-xs text-text-primary leading-relaxed">
                    {completedResult.summary_narrative}
                  </div>

                  {completedResult.post_hoc_overlap && (
                    <div className="p-3.5 rounded-sm bg-amber/10 border border-amber/40 text-xs space-y-2">
                      <div className="font-mono text-[10px] uppercase tracking-wider text-amber font-semibold flex items-center gap-1.5">
                        <AlertTriangle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                        Optional Post-Hoc Diagnostic Overlap (Label:{' '}
                        {completedResult.post_hoc_overlap.label_column})
                      </div>
                      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 font-mono text-[11px] text-text-primary tabular-nums">
                        <div>
                          True Fraud Captured:{' '}
                          {completedResult.post_hoc_overlap.flagged_true_fraud_overlap} (
                          {completedResult.post_hoc_overlap.fraud_capture_rate_pct}%)
                        </div>
                        <div>
                          Genuine Outliers:{' '}
                          {completedResult.post_hoc_overlap.flagged_genuine_outliers}
                        </div>
                        <div>
                          Label Precision:{' '}
                          {completedResult.post_hoc_overlap.anomaly_precision_vs_label_pct}%
                        </div>
                        <div>
                          Genuine Outlier Share:{' '}
                          {completedResult.post_hoc_overlap.genuine_false_alarm_rate_pct}%
                        </div>
                      </div>
                      <p className="text-[11px] text-text-secondary">
                        {completedResult.post_hoc_overlap.note}
                      </p>
                    </div>
                  )}
                </div>
              </SectionCard>

              {/* Charts: Score Histogram + 2D PCA Projection */}
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
                <SectionCard
                  className="lg:col-span-6"
                  eyebrow="0–100 Severity Distribution"
                  title="Anomaly Score Histogram (Statistical Rarity Scale)"
                  actions={<BarChart3 className="w-4 h-4 text-cyan" aria-hidden="true" />}
                >
                  <div className="h-72">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={completedResult.score_histogram}
                        margin={{ top: 10, right: 15, left: 0, bottom: 10 }}
                      >
                        <CartesianGrid strokeDasharray="2 2" stroke="#243C52" />
                        <XAxis
                          dataKey="bin_label"
                          stroke="#8FA3B8"
                          fontSize={10}
                          fontFamily="monospace"
                        />
                        <YAxis stroke="#8FA3B8" fontSize={10} fontFamily="monospace" />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: '#0B1B2B',
                            borderColor: '#243C52',
                            fontSize: '11px',
                            color: '#EAF0F5',
                          }}
                        />
                        <Legend wrapperStyle={{ fontSize: '10px', fontFamily: 'monospace' }} />
                        <Bar dataKey="normal_count" name="Typical" stackId="a" fill="#00BFA5" />
                        <Bar dataKey="anomaly_count" name="Anomaly" stackId="a" fill="#EF5350" />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </SectionCard>

                <SectionCard
                  className="lg:col-span-6"
                  eyebrow="PCA Manifold View"
                  title="2D PCA Projection: Typical vs. Statistical Outliers"
                  actions={
                    <span className="font-mono text-[10px] text-text-secondary tabular-nums">
                      Var: {completedResult.pca_variance_explained_pct.join('% / ')}%
                    </span>
                  }
                >
                  <div className="h-72">
                    <ResponsiveContainer width="100%" height="100%">
                      <ScatterChart margin={{ top: 10, right: 15, left: 0, bottom: 10 }}>
                        <CartesianGrid strokeDasharray="2 2" stroke="#243C52" />
                        <XAxis
                          type="number"
                          dataKey="pc1"
                          name="PC1"
                          stroke="#8FA3B8"
                          fontSize={10}
                          fontFamily="monospace"
                        />
                        <YAxis
                          type="number"
                          dataKey="pc2"
                          name="PC2"
                          stroke="#8FA3B8"
                          fontSize={10}
                          fontFamily="monospace"
                        />
                        <ZAxis
                          type="number"
                          dataKey="anomaly_score"
                          range={[30, 140]}
                          name="Anomaly Score"
                        />
                        <Tooltip
                          cursor={{ strokeDasharray: '3 3' }}
                          contentStyle={{
                            backgroundColor: '#0B1B2B',
                            borderColor: '#243C52',
                            fontSize: '11px',
                            color: '#EAF0F5',
                          }}
                          formatter={(val: unknown, name: unknown) => [String(val), String(name)]}
                        />
                        <Legend wrapperStyle={{ fontSize: '10px', fontFamily: 'monospace' }} />
                        <Scatter
                          name="Typical Transactions"
                          data={scatterNormal}
                          fill="#00BFA5"
                          fillOpacity={0.55}
                        />
                        <Scatter
                          name="Detected Anomalies"
                          data={scatterAnomalies}
                          fill="#EF5350"
                          fillOpacity={0.9}
                        />
                      </ScatterChart>
                    </ResponsiveContainer>
                  </div>
                </SectionCard>
              </div>

              {/* Outlier Table + Detailed Transaction Inspector */}
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
                <SectionCard
                  className="lg:col-span-7"
                  noPadding
                  eyebrow="Outlier Queue"
                  title={`Scored Transactions (${filteredTransactions.length} matching)`}
                  actions={
                    <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
                      <div className="relative">
                        <Search
                          className="w-3.5 h-3.5 text-text-secondary absolute left-2.5 top-2.5 pointer-events-none"
                          aria-hidden="true"
                        />
                        <input
                          type="text"
                          value={searchQuery}
                          onChange={(e) => {
                            setSearchQuery(e.target.value);
                            setTablePage(1);
                          }}
                          placeholder="Filter TxID / reason..."
                          aria-label="Filter scored anomaly transactions"
                          className="aml-input pl-8 pr-2.5 w-40 font-mono"
                        />
                      </div>

                      <select
                        value={filterMode}
                        onChange={(e) => {
                          setFilterMode(
                            e.target.value as 'anomalies_only' | 'all' | 'normal_only'
                          );
                          setTablePage(1);
                        }}
                        aria-label="Filter transactions by outlier status"
                        className="aml-input w-36 font-mono"
                      >
                        <option value="anomalies_only">Anomalies Only</option>
                        <option value="all">All Scored Rows</option>
                        <option value="normal_only">Typical Only</option>
                      </select>

                      <Button
                        size="sm"
                        variant="secondary"
                        leftIcon={<ArrowUpDown className="w-3 h-3" aria-hidden="true" />}
                        onClick={() =>
                          setSortBy((prev) =>
                            prev === 'score_desc'
                              ? 'score_asc'
                              : prev === 'score_asc'
                                ? 'row_asc'
                                : 'score_desc'
                          )
                        }
                      >
                        {sortBy === 'score_desc'
                          ? 'Score ↓'
                          : sortBy === 'score_asc'
                            ? 'Score ↑'
                            : 'Row #'}
                      </Button>
                    </div>
                  }
                >
                  <DataTable
                    columns={outlierColumns}
                    data={pagedTransactions}
                    keyExtractor={(t) => t.row_number}
                    onRowClick={(t) => setSelectedTransaction(t)}
                    caption="Unsupervised anomaly detection transaction queue"
                    emptyTitle="No Matching Rows"
                    emptyMessage="Change filter mode or search text to view transactions."
                    className="border-0 shadow-none rounded-none"
                  />
                  {filteredTransactions.length > 0 && (
                    <Pagination
                      currentPage={safeTablePage}
                      totalPages={totalPages}
                      totalItems={filteredTransactions.length}
                      pageSize={TABLE_PAGE_SIZE}
                      onPageChange={setTablePage}
                    />
                  )}
                </SectionCard>

                <SectionCard
                  className="lg:col-span-5"
                  eyebrow="Outlier Feature Inspector"
                  title={
                    selectedTransaction ? selectedTransaction.transaction_id : 'Select a Row'
                  }
                  actions={
                    selectedTransaction ? (
                      <Badge
                        variant={selectedTransaction.is_anomaly ? 'FRAUD' : 'GENUINE'}
                        label={
                          selectedTransaction.is_anomaly
                            ? 'STATISTICAL ANOMALY'
                            : 'TYPICAL PATTERN'
                        }
                      />
                    ) : undefined
                  }
                >
                  {selectedTransaction ? (
                    <div className="space-y-4 text-xs">
                      <div className="grid grid-cols-2 gap-2 font-mono">
                        <div className="p-2.5 rounded-sm bg-surface-elevated border border-border">
                          <span className="text-[9px] text-text-secondary uppercase block">
                            Anomaly Score (0–100)
                          </span>
                          <span className="text-xl font-bold text-fraud tabular-nums">
                            {selectedTransaction.anomaly_score.toFixed(1)}
                          </span>
                        </div>
                        <div className="p-2.5 rounded-sm bg-surface-elevated border border-border">
                          <span className="text-[9px] text-text-secondary uppercase block">
                            Raw Detector Score
                          </span>
                          <span className="text-sm font-bold text-text-primary tabular-nums">
                            {selectedTransaction.raw_anomaly_score.toFixed(4)}
                          </span>
                        </div>
                      </div>

                      <div className="p-3 rounded-sm bg-sidebar border border-cyan/30 text-text-primary leading-relaxed">
                        {selectedTransaction.explanation_summary}
                      </div>

                      <div className="space-y-2">
                        <div className="font-mono text-[10px] uppercase text-amber font-semibold">
                          Why Was This Transaction Unusual?
                        </div>
                        {selectedTransaction.top_deviations.length === 0 ? (
                          <p className="text-[11px] font-mono text-text-secondary">
                            No single-feature spike; flagged via multivariate density geometry.
                          </p>
                        ) : (
                          <ul className="space-y-2">
                            {selectedTransaction.top_deviations.map((dev, i) => (
                              <li
                                key={i}
                                className="p-2.5 rounded-sm bg-surface-elevated border border-border space-y-1"
                              >
                                <div className="flex justify-between font-mono text-[10px] gap-2">
                                  <span className="text-cyan font-semibold truncate">
                                    {dev.feature_name}
                                  </span>
                                  <span className="text-amber shrink-0">
                                    {dev.baseline_reference}
                                  </span>
                                </div>
                                <p className="text-[11px] text-text-primary">{dev.reason}</p>
                              </li>
                            ))}
                          </ul>
                        )}
                      </div>

                      <div className="p-2.5 rounded-sm bg-surface-elevated border border-border text-[10px] font-mono text-text-secondary flex items-start gap-2">
                        <CheckCircle2 className="w-3.5 h-3.5 text-teal shrink-0 mt-0.5" aria-hidden="true" />
                        <span>
                          Outlier notice: An anomaly score ranks statistical rarity relative to unlabelled records and is never equivalent to fraud probability or confirmed fraudulent intent.
                        </span>
                      </div>
                    </div>
                  ) : (
                    <EmptyState
                      title="No Row Selected"
                      message="Click any row in the anomaly queue to inspect its multivariate deviation signals."
                    />
                  )}
                </SectionCard>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
};
