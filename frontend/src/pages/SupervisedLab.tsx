import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  Cpu,
  Database,
  FileSpreadsheet,
  History,
  Lock,
  Play,
  RefreshCw,
  Search,
  ShieldAlert,
  ShieldCheck,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { extractErrorMessage } from '../services/api';
import { supervisedService } from '../services/supervisedService';
import type {
  SupervisedCatalogResponse,
  SupervisedDatasetInspectResponse,
  SupervisedModelResult,
  SupervisedRunResult,
  SupervisedRunStatusResponse,
  SupervisedRunSummaryItem,
} from '../types/api';
import { Badge } from '../components/common/Badge';
import { Button } from '../components/common/Button';
import { DataTable, type DataTableColumn } from '../components/common/DataTable';
import { EmptyState } from '../components/common/EmptyState';
import { ErrorBanner } from '../components/common/ErrorBanner';
import { PageHeader } from '../components/common/PageHeader';
import { SectionCard } from '../components/common/SectionCard';
import { SkeletonCard, SkeletonMetricCard } from '../components/common/Skeleton';
import { StatCard } from '../components/common/StatCard';
import { useToast } from '../components/common/ToastProvider';

const MODEL_COLORS: Record<string, string> = {
  logistic_regression: '#8FA3B8',
  decision_tree: '#F0A44B',
  lightgbm: '#00BFA5',
  xgboost: '#22B8CF',
  catboost: '#EF5350',
};

const WORKFLOW_STAGES = [
  '1. Select Dataset',
  '2. Configure Features',
  '3. Configure Training',
  '4. Train Model',
  '5. Evaluate Results',
];

export const SupervisedLab: React.FC = () => {
  const navigate = useNavigate();
  const toast = useToast();
  const [searchParams] = useSearchParams();

  const [catalog, setCatalog] = useState<SupervisedCatalogResponse | null>(null);
  const [selectedDatasetRef, setSelectedDatasetRef] = useState<string>('');
  const [inspection, setInspection] = useState<SupervisedDatasetInspectResponse | null>(null);
  const [selectedTarget, setSelectedTarget] = useState<string>('');
  const [selectedFeatures, setSelectedFeatures] = useState<string[]>([]);
  const [featureSearch, setFeatureSearch] = useState<string>('');

  // Training Config State
  const [selectedModelIds, setSelectedModelIds] = useState<string[]>([
    'logistic_regression',
    'decision_tree',
    'lightgbm',
    'xgboost',
    'catboost',
  ]);
  const [splitStrategy, setSplitStrategy] = useState<'chronological' | 'stratified_random'>(
    'chronological'
  );
  const [trainRatio, setTrainRatio] = useState<number>(0.75);
  const [maxRows, setMaxRows] = useState<number | null>(25000);
  const [scalerType, setScalerType] = useState<'robust' | 'standard'>('robust');
  const [imbalanceStrategy, setImbalanceStrategy] = useState<'balanced_weights' | 'none'>(
    'balanced_weights'
  );
  const [decisionThreshold, setDecisionThreshold] = useState<number>(0.5);
  const [randomSeed, setRandomSeed] = useState<number>(42);

  // Status & Polling
  const [loadingCatalog, setLoadingCatalog] = useState<boolean>(true);
  const [loadingInspect, setLoadingInspect] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [activeRun, setActiveRun] = useState<SupervisedRunStatusResponse | null>(null);
  const [completedResult, setCompletedResult] = useState<SupervisedRunResult | null>(null);
  const [pastRuns, setPastRuns] = useState<SupervisedRunSummaryItem[]>([]);
  const [activeCurveTab, setActiveCurveTab] = useState<'pr' | 'roc'>('pr');
  const [selectedDetailModelId, setSelectedDetailModelId] = useState<string>('');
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
      const runsRes = await supervisedService.listRuns();
      setPastRuns(runsRes.runs);
    } catch {
      // Non-fatal if history empty
    }
  }, []);

  useEffect(() => {
    const init = async () => {
      try {
        setLoadingCatalog(true);
        const [cat, runsRes] = await Promise.all([
          supervisedService.getCatalog(),
          supervisedService.listRuns(),
        ]);
        setCatalog(cat);
        setPastRuns(runsRes.runs);

        const paramRef = searchParams.get('dataset_ref');
        const paramTarget = searchParams.get('target');
        const matchedRef =
          paramRef && cat.datasets.some((d) => d.dataset_ref === paramRef)
            ? paramRef
            : cat.datasets.find((d) => d.target_validation_status === 'VALID_BINARY_SUPERVISED')
                ?.dataset_ref ||
              cat.datasets[0]?.dataset_ref ||
              '';

        if (matchedRef) {
          setSelectedDatasetRef(matchedRef);
          if (paramTarget) setSelectedTarget(paramTarget);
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
    const runInspect = async () => {
      try {
        setLoadingInspect(true);
        setInspection(null);
        setSelectedFeatures([]);
        setError(null);
        const paramRef = searchParams.get('dataset_ref');
        const paramTarget =
          paramRef === selectedDatasetRef ? searchParams.get('target') || undefined : undefined;
        const res = await supervisedService.inspectDataset(selectedDatasetRef, paramTarget);
        if (!cancelled) {
          setInspection(res);
          setSelectedTarget(res.selected_target_column || '');
          setSelectedFeatures(res.allowed_feature_columns);
          setSplitStrategy(res.chronological_split_available ? 'chronological' : 'stratified_random');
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
    runInspect();
    return () => {
      cancelled = true;
    };
  }, [selectedDatasetRef]);

  const handleTargetChange = async (nextTarget: string) => {
    setSelectedTarget(nextTarget);
    if (!selectedDatasetRef) return;
    try {
      setLoadingInspect(true);
      setError(null);
      const res = await supervisedService.inspectDataset(selectedDatasetRef, nextTarget);
      setInspection(res);
      setSelectedFeatures(res.allowed_feature_columns);
    } catch (err: unknown) {
      setError(extractErrorMessage(err));
    } finally {
      setLoadingInspect(false);
    }
  };

  const toggleModelSelection = (mid: string) => {
    setSelectedModelIds((prev) =>
      prev.includes(mid) ? prev.filter((x) => x !== mid) : [...prev, mid]
    );
  };

  const toggleFeatureSelection = (col: string) => {
    setSelectedFeatures((prev) =>
      prev.includes(col) ? prev.filter((x) => x !== col) : [...prev, col]
    );
  };

  const pollRunUntilDone = (runId: string) => {
    clearPollTimer();
    const tick = async () => {
      try {
        const st = await supervisedService.getRunStatus(runId);
        setActiveRun(st);
        if (st.status === 'completed' && st.result) {
          setCompletedResult(st.result);
          setSelectedDetailModelId(st.result.best_model_id);
          toast.success(
            `Training complete: ${st.result.best_model_name} led test PR-AUC.`
          );
          loadRunsHistory();
          return;
        }
        if (st.status === 'failed') {
          const msg = st.error_message || 'Supervised training run failed.';
          setError(msg);
          toast.error(msg);
          return;
        }
        pollTimerRef.current = window.setTimeout(tick, 750);
      } catch (err: unknown) {
        const msg = extractErrorMessage(err);
        setError(msg);
        toast.error(msg);
      }
    };
    pollTimerRef.current = window.setTimeout(tick, 500);
  };

  const handleStartTraining = async () => {
    if (!inspection || !inspection.target_is_valid || !selectedTarget) {
      setError('Select a dataset with a validated binary fraud target before training.');
      return;
    }
    if (selectedFeatures.length === 0) {
      setError('Select at least one permitted feature column.');
      return;
    }
    if (selectedModelIds.length === 0) {
      setError('Select at least one supervised algorithm to train.');
      return;
    }

    try {
      setError(null);
      setCompletedResult(null);
      const runStart = await supervisedService.startTraining({
        dataset_ref: selectedDatasetRef,
        target_column: selectedTarget,
        model_ids: selectedModelIds,
        selected_features: selectedFeatures,
        split_strategy: splitStrategy,
        train_ratio: trainRatio,
        max_rows: maxRows,
        scaler_type: scalerType,
        imbalance_strategy: imbalanceStrategy,
        decision_threshold: decisionThreshold,
        random_seed: randomSeed,
      });
      setActiveRun(runStart);
      toast.info(`Started supervised experiment ${runStart.run_id}`);
      pollRunUntilDone(runStart.run_id);
    } catch (err: unknown) {
      const msg = extractErrorMessage(err);
      setError(msg);
      toast.error(msg);
    }
  };

  const handleLoadPastRun = async (runId: string) => {
    try {
      setError(null);
      const st = await supervisedService.getRunStatus(runId);
      setActiveRun(st);
      if (st.result) {
        setCompletedResult(st.result);
        setSelectedDetailModelId(st.result.best_model_id);
        toast.info(`Loaded experiment ${runId}`);
      }
    } catch (err: unknown) {
      setError(extractErrorMessage(err));
    }
  };

  const filteredAllowedFeatures = useMemo(() => {
    const all = inspection?.allowed_feature_columns || [];
    const q = featureSearch.trim().toLowerCase();
    if (!q) return all;
    return all.filter((c) => c.toLowerCase().includes(q));
  }, [inspection, featureSearch]);

  const barComparisonData = useMemo(() => {
    if (!completedResult) return [];
    return completedResult.models.map((m) => ({
      name: m.display_name.replace(' Classifier', ''),
      'PR-AUC': Number((m.metrics.pr_auc * 100).toFixed(2)),
      'ROC-AUC': Number((m.metrics.roc_auc * 100).toFixed(2)),
      F1: Number((m.metrics.f1_score * 100).toFixed(2)),
      Precision: Number((m.metrics.precision * 100).toFixed(2)),
      Recall: Number((m.metrics.recall * 100).toFixed(2)),
    }));
  }, [completedResult]);

  const activeDetailModel = useMemo(() => {
    if (!completedResult || completedResult.models.length === 0) return null;
    return (
      completedResult.models.find((m) => m.model_id === selectedDetailModelId) ||
      completedResult.models[0]
    );
  }, [completedResult, selectedDetailModelId]);

  const isTrainingBusy =
    activeRun !== null && (activeRun.status === 'queued' || activeRun.status === 'running');

  const activeStageIdx = completedResult
    ? 4
    : isTrainingBusy
      ? 3
      : selectedModelIds.length > 0 && selectedFeatures.length > 0 && inspection?.target_is_valid
        ? 2
        : inspection
          ? 1
          : 0;

  const comparisonColumns: DataTableColumn<SupervisedModelResult>[] = [
    {
      key: 'model',
      header: 'Model',
      render: (m) => {
        const isBest = m.model_id === completedResult?.best_model_id;
        return (
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-semibold text-text-primary">{m.display_name}</span>
            {isBest && <Badge variant="RESOLVED" label="Best PR-AUC" />}
          </div>
        );
      },
    },
    {
      key: 'pr_auc',
      header: 'PR-AUC',
      align: 'right',
      render: (m) => (
        <span className="font-mono font-bold text-teal tabular-nums">
          {(m.metrics.pr_auc * 100).toFixed(2)}%
        </span>
      ),
    },
    {
      key: 'roc_auc',
      header: 'ROC-AUC',
      align: 'right',
      render: (m) => (
        <span className="font-mono text-cyan tabular-nums">
          {(m.metrics.roc_auc * 100).toFixed(2)}%
        </span>
      ),
    },
    {
      key: 'precision',
      header: 'Precision',
      align: 'right',
      render: (m) => (
        <span className="font-mono text-text-primary tabular-nums">
          {(m.metrics.precision * 100).toFixed(2)}%
        </span>
      ),
    },
    {
      key: 'recall',
      header: 'Recall',
      align: 'right',
      render: (m) => (
        <span className="font-mono text-text-primary tabular-nums">
          {(m.metrics.recall * 100).toFixed(2)}%
        </span>
      ),
    },
    {
      key: 'f1',
      header: 'F1-Score',
      align: 'right',
      render: (m) => (
        <span className="font-mono text-text-primary tabular-nums">
          {(m.metrics.f1_score * 100).toFixed(2)}%
        </span>
      ),
    },
    {
      key: 'cm',
      header: 'TP / FP / FN / TN',
      align: 'right',
      render: (m) => (
        <span className="font-mono text-[11px] text-text-secondary tabular-nums whitespace-nowrap">
          {m.confusion_matrix.tp} / {m.confusion_matrix.fp} / {m.confusion_matrix.fn} /{' '}
          {m.confusion_matrix.tn}
        </span>
      ),
    },
    {
      key: 'time',
      header: 'Train Time',
      align: 'right',
      render: (m) => (
        <span className="font-mono text-text-secondary tabular-nums">
          {m.training_time_sec.toFixed(2)}s
        </span>
      ),
    },
  ];

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Phase 15 // Isolated ML Experimentation"
        title="Supervised Learning Lab"
        description="Configure dataset splits, train-only preprocessing, and imbalance weights across five supervised classifiers with strict leakage quarantine and sealed holdout protection."
        actions={
          <Button
            variant="secondary"
            size="sm"
            leftIcon={<FileSpreadsheet className="w-3.5 h-3.5 text-teal" aria-hidden="true" />}
            onClick={() => navigate('/datasets')}
          >
            Upload CSV in Dataset Studio
          </Button>
        }
      />

      {/* 5-Stage Interactive Progress Stepper */}
      <div
        className="aml-panel px-4 py-3 grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2 text-xs font-mono"
        aria-label="Supervised workflow stages"
      >
        {WORKFLOW_STAGES.map((label, idx) => {
          const isCurrent = idx === activeStageIdx;
          const isDone = idx < activeStageIdx;
          return (
            <div
              key={label}
              className={`px-3 py-2 rounded-sm border flex items-center gap-2 ${
                isCurrent
                  ? 'border-teal bg-teal/15 text-teal font-semibold'
                  : isDone
                    ? 'border-teal/35 bg-surface-elevated text-text-primary'
                    : 'border-border-subtle bg-sidebar/50 text-text-secondary'
              }`}
            >
              <CheckCircle2
                className={`w-3.5 h-3.5 shrink-0 ${isCurrent || isDone ? 'opacity-100' : 'opacity-35'}`}
                aria-hidden="true"
              />
              <span className="truncate text-[11px]">{label}</span>
            </div>
          );
        })}
      </div>

      {/* Isolation & Academic Context Banner */}
      <div className="rounded-sm border border-amber/40 bg-amber/10 p-4 text-xs flex items-start gap-3">
        <ShieldAlert className="w-4 h-4 text-amber shrink-0 mt-0.5" aria-hidden="true" />
        <div className="space-y-1 leading-relaxed">
          <div className="font-mono text-[11px] uppercase tracking-wider font-semibold text-amber">
            Experimental Isolation, Sealed Holdout Protection &amp; Synthetic Dataset Scope
          </div>
          <p className="text-text-primary/90">
            Lab models write strictly to <code className="text-cyan">results/workspace_sessions/supervised_runs/</code> and never overwrite live Stage 6–14 production checkpoints. Sealed evaluation holdouts (<code className="text-text-primary">upi_fraud_demo_20k.csv</code>, <code className="text-text-primary">stage8_34k</code>, test/validation CSVs) remain excluded. Results reflect internal splits on synthetic/demo data and do not claim real-world production accuracy.
          </p>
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
          {/* Context Cards: Features (X) vs Target (y) vs Quarantined Leakage */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
            <div className="aml-panel p-4 flex items-start gap-2.5">
              <BookOpen className="w-4 h-4 text-teal shrink-0 mt-0.5" aria-hidden="true" />
              <div>
                <h3 className="font-mono text-[11px] uppercase font-semibold text-teal">
                  Input Features (X)
                </h3>
                <p className="text-text-secondary mt-1 leading-relaxed">
                  Pre-authorization behavioral telemetry available before clearing (amount, velocity, device trust, account tenure).
                </p>
              </div>
            </div>
            <div className="aml-panel p-4 flex items-start gap-2.5">
              <ShieldCheck className="w-4 h-4 text-cyan shrink-0 mt-0.5" aria-hidden="true" />
              <div>
                <h3 className="font-mono text-[11px] uppercase font-semibold text-cyan">
                  Target Label (y)
                </h3>
                <p className="text-text-secondary mt-1 leading-relaxed">
                  Validated binary outcome (<code>0 = Genuine</code>, <code>1 = Fraud</code>) withheld from test evaluation rows.
                </p>
              </div>
            </div>
            <div className="aml-panel p-4 flex items-start gap-2.5">
              <Lock className="w-4 h-4 text-fraud shrink-0 mt-0.5" aria-hidden="true" />
              <div>
                <h3 className="font-mono text-[11px] uppercase font-semibold text-fraud">
                  Leakage Quarantine
                </h3>
                <p className="text-text-secondary mt-1 leading-relaxed">
                  Post-outcome labels (<code>Fraud_Type</code>, <code>Transaction_Status</code>), entity IDs, and raw timestamps are strictly blocked from <code>X</code>.
                </p>
              </div>
            </div>
          </div>

          {/* Stages 1 & 2: Dataset, Target, Feature Selection & Past Runs */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
            <SectionCard
              className="lg:col-span-8"
              eyebrow="Stages 1 & 2 // Dataset, Target & Features"
              title="Select Dataset Source, Binary Target & Safe Feature Matrix"
              actions={
                inspection ? (
                  <Badge
                    variant="UNDER_REVIEW"
                    label={`${inspection.total_rows.toLocaleString()} rows × ${inspection.total_columns} cols`}
                  />
                ) : undefined
              }
            >
              <div className="space-y-4">
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  <div>
                    <label
                      htmlFor="sup-dataset-select"
                      className="block text-[10px] font-mono uppercase text-text-secondary mb-1"
                    >
                      Stage 1 · Dataset Source (Isolated Studio &amp; Curated Data)
                    </label>
                    <select
                      id="sup-dataset-select"
                      value={selectedDatasetRef}
                      onChange={(e) => {
                        setSelectedTarget('');
                        setSelectedDatasetRef(e.target.value);
                      }}
                      className="aml-input font-mono"
                    >
                      {(catalog?.datasets || []).map((ds) => (
                        <option key={ds.dataset_ref} value={ds.dataset_ref}>
                          {ds.name} ({ds.rows.toLocaleString()} rows,{' '}
                          {ds.target_validation_status === 'VALID_BINARY_SUPERVISED'
                            ? `target: ${ds.detected_target_column}`
                            : 'no binary target'}
                          )
                        </option>
                      ))}
                    </select>
                  </div>

                  <div>
                    <label
                      htmlFor="sup-target-select"
                      className="block text-[10px] font-mono uppercase text-text-secondary mb-1"
                    >
                      Stage 1 · Explicit Target Label (y)
                    </label>
                    <select
                      id="sup-target-select"
                      value={selectedTarget}
                      onChange={(e) => handleTargetChange(e.target.value)}
                      disabled={loadingInspect || !inspection}
                      className="aml-input font-mono"
                    >
                      <option value="">-- Select binary target column --</option>
                      {(inspection?.valid_binary_targets || []).map((col) => (
                        <option key={col} value={col}>
                          {col} (Validated Binary Target)
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                {loadingInspect ? (
                  <SkeletonCard lines={4} />
                ) : inspection ? (
                  <div className="space-y-4">
                    <div
                      className={`p-3 rounded-sm border text-xs flex items-start gap-2.5 ${
                        inspection.target_is_valid
                          ? 'bg-teal/10 border-teal/35 text-text-primary'
                          : 'bg-fraud/10 border-fraud/35 text-text-primary'
                      }`}
                    >
                      {inspection.target_is_valid ? (
                        <CheckCircle2 className="w-4 h-4 text-teal shrink-0 mt-0.5" aria-hidden="true" />
                      ) : (
                        <AlertTriangle className="w-4 h-4 text-fraud shrink-0 mt-0.5" aria-hidden="true" />
                      )}
                      <div>
                        <div className="font-mono text-[11px] font-semibold">
                          {inspection.target_validation_message}
                        </div>
                        <div className="text-[11px] text-text-secondary mt-0.5">
                          {inspection.chronological_split_available
                            ? `Timestamp '${inspection.timestamp_column}' detected — chronological split enabled by default.`
                            : 'No chronological timestamp detected — stratified random split preserves fraud prevalence.'}
                        </div>
                      </div>
                    </div>

                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                      <StatCard
                        title="Genuine (Class 0)"
                        value={inspection.class_distribution.genuine_count.toLocaleString()}
                        subtitle="Majority baseline"
                        accent="teal"
                      />
                      <StatCard
                        title="Fraud (Class 1)"
                        value={inspection.class_distribution.fraud_count.toLocaleString()}
                        subtitle={`${inspection.class_distribution.fraud_prevalence_pct.toFixed(2)}% prevalence`}
                        accent="red"
                      />
                      <StatCard
                        title="Imbalance Ratio"
                        value={inspection.class_distribution.imbalance_ratio || 'N/A'}
                        subtitle="Genuine : Fraud"
                        accent="amber"
                      />
                      <StatCard
                        title="Selected Features"
                        value={`${selectedFeatures.length} / ${inspection.allowed_feature_columns.length}`}
                        subtitle={`${inspection.quarantined_columns.length} quarantined`}
                        accent="cyan"
                      />
                    </div>

                    {/* Stage 2: Feature Selection & Quarantine */}
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                      <div className="rounded-sm border border-border bg-sidebar p-3 space-y-2">
                        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border pb-1.5">
                          <span className="font-mono text-[10px] uppercase text-teal font-semibold">
                            Stage 2 · Permitted Features (X)
                          </span>
                          <div className="flex gap-2 text-[10px] font-mono">
                            <button
                              type="button"
                              onClick={() => setSelectedFeatures(inspection.allowed_feature_columns)}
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
                            aria-label="Filter permitted feature columns"
                            value={featureSearch}
                            onChange={(e) => setFeatureSearch(e.target.value)}
                            className="aml-input pl-8 font-mono"
                          />
                        </div>

                        <div className="max-h-40 overflow-y-auto space-y-1 pr-1">
                          {filteredAllowedFeatures.map((col) => {
                            const checked = selectedFeatures.includes(col);
                            return (
                              <label
                                key={col}
                                className="flex items-center gap-2 text-[11px] font-mono text-text-primary cursor-pointer hover:bg-surface px-1.5 py-0.5 rounded-sm"
                              >
                                <input
                                  type="checkbox"
                                  checked={checked}
                                  onChange={() => toggleFeatureSelection(col)}
                                  className="accent-[#00BFA5]"
                                />
                                <span className="truncate">{col}</span>
                              </label>
                            );
                          })}
                        </div>
                      </div>

                      <div className="rounded-sm border border-border bg-sidebar p-3 space-y-2">
                        <div className="border-b border-border pb-1.5">
                          <span className="font-mono text-[10px] uppercase text-amber font-semibold flex items-center gap-1">
                            <Lock className="w-3 h-3 shrink-0" aria-hidden="true" />
                            Quarantined Leakage &amp; ID Columns ({inspection.quarantined_columns.length})
                          </span>
                        </div>
                        <div className="max-h-52 overflow-y-auto space-y-1.5 pr-1">
                          {inspection.quarantined_columns.map((q) => (
                            <div
                              key={q.column_name}
                              className="text-[11px] bg-surface-elevated border border-border rounded-sm px-2.5 py-1.5"
                            >
                              <div className="font-mono font-semibold text-amber flex items-center justify-between gap-2">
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

            {/* Recent Experiments Archive */}
            <SectionCard
              className="lg:col-span-4"
              eyebrow="Experiment Archive"
              title={`Recent Lab Runs (${pastRuns.length})`}
              actions={<History className="w-4 h-4 text-cyan" aria-hidden="true" />}
            >
              <div className="space-y-3">
                {pastRuns.length === 0 ? (
                  <EmptyState
                    title="No Experiments Saved"
                    message="Configure training stages below and launch an experiment to log runs here."
                  />
                ) : (
                  <div className="space-y-2 max-h-72 overflow-y-auto pr-1">
                    {pastRuns.slice(0, 8).map((r) => (
                      <button
                        key={r.run_id}
                        type="button"
                        onClick={() => handleLoadPastRun(r.run_id)}
                        className={`w-full text-left p-2.5 rounded-sm border transition-colors ${
                          completedResult?.run_id === r.run_id
                            ? 'border-teal bg-teal/12'
                            : 'border-border bg-surface-elevated hover:border-cyan'
                        }`}
                      >
                        <div className="flex items-center justify-between font-mono text-[10px]">
                          <span className="text-teal font-semibold">{r.best_model_name}</span>
                          <span className="text-text-primary tabular-nums">
                            PR-AUC {(r.best_pr_auc * 100).toFixed(1)}%
                          </span>
                        </div>
                        <div className="text-[11px] text-text-primary truncate mt-0.5">
                          {r.dataset_name}
                        </div>
                        <div className="text-[10px] font-mono text-text-secondary mt-0.5">
                          {r.model_count} models · {r.split_strategy} · {r.target_column}
                        </div>
                      </button>
                    ))}
                  </div>
                )}

                <div className="p-3 rounded-sm bg-sidebar border border-border text-[10px] font-mono text-text-secondary leading-relaxed">
                  <Database className="w-3.5 h-3.5 text-teal inline mr-1.5" aria-hidden="true" />
                  Preprocessors (Imputer + Scaler + OneHotEncoder) fit strictly on <code>X_train</code> inside each run.
                </div>
              </div>
            </SectionCard>
          </div>

          {/* Stages 3 & 4: Training Config & Execution */}
          <SectionCard
            eyebrow="Stages 3 & 4 // Split, Preprocessing, Algorithms & Execution"
            title="Configure Split Strategy, Imbalance Weights, Sample Cap & Algorithms"
            actions={
              <Badge variant="default" label={`${selectedModelIds.length} algorithm(s) selected`} />
            }
          >
            <div className="space-y-5">
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3 text-xs">
                <div>
                  <label
                    htmlFor="sup-split-strategy"
                    className="block text-[10px] font-mono uppercase text-text-secondary mb-1"
                  >
                    Split Strategy
                  </label>
                  <select
                    id="sup-split-strategy"
                    value={splitStrategy}
                    onChange={(e) =>
                      setSplitStrategy(e.target.value as 'chronological' | 'stratified_random')
                    }
                    className="aml-input font-mono"
                  >
                    <option
                      value="chronological"
                      disabled={!inspection?.chronological_split_available}
                    >
                      Chronological (Time-Ordered)
                    </option>
                    <option value="stratified_random">Stratified Random</option>
                  </select>
                </div>

                <div>
                  <label
                    htmlFor="sup-train-ratio"
                    className="block text-[10px] font-mono uppercase text-text-secondary mb-1"
                  >
                    Train / Internal Test Split
                  </label>
                  <select
                    id="sup-train-ratio"
                    value={trainRatio}
                    onChange={(e) => setTrainRatio(parseFloat(e.target.value))}
                    className="aml-input font-mono"
                  >
                    <option value={0.7}>70% Train / 30% Test</option>
                    <option value={0.75}>75% Train / 25% Test</option>
                    <option value={0.8}>80% Train / 20% Test</option>
                  </select>
                </div>

                <div>
                  <label
                    htmlFor="sup-imbalance"
                    className="block text-[10px] font-mono uppercase text-text-secondary mb-1"
                  >
                    Imbalance Handling
                  </label>
                  <select
                    id="sup-imbalance"
                    value={imbalanceStrategy}
                    onChange={(e) =>
                      setImbalanceStrategy(e.target.value as 'balanced_weights' | 'none')
                    }
                    className="aml-input font-mono"
                  >
                    <option value="balanced_weights">Balanced Class Weights</option>
                    <option value="none">Unweighted (Raw Priors)</option>
                  </select>
                </div>

                <div>
                  <label
                    htmlFor="sup-scaler"
                    className="block text-[10px] font-mono uppercase text-text-secondary mb-1"
                  >
                    Feature Scaler (Train-Only)
                  </label>
                  <select
                    id="sup-scaler"
                    value={scalerType}
                    onChange={(e) => setScalerType(e.target.value as 'robust' | 'standard')}
                    className="aml-input font-mono"
                  >
                    <option value="robust">RobustScaler (Median / IQR)</option>
                    <option value="standard">StandardScaler (Mean / Std)</option>
                  </select>
                </div>

                <div>
                  <label
                    htmlFor="sup-max-rows"
                    className="block text-[10px] font-mono uppercase text-text-secondary mb-1"
                  >
                    Sample Size Cap
                  </label>
                  <select
                    id="sup-max-rows"
                    value={maxRows === null ? 'all' : String(maxRows)}
                    onChange={(e) =>
                      setMaxRows(e.target.value === 'all' ? null : Number(e.target.value))
                    }
                    className="aml-input font-mono"
                  >
                    <option value="10000">10,000 rows (Fast Demo)</option>
                    <option value="25000">25,000 rows (Balanced)</option>
                    <option value="all">Full Dataset (All Rows)</option>
                  </select>
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs items-center bg-surface-elevated border border-border rounded-sm p-3.5">
                <div>
                  <div className="flex justify-between font-mono text-[10px] text-text-secondary mb-1">
                    <span>DECISION THRESHOLD</span>
                    <span className="text-teal font-semibold tabular-nums">
                      {decisionThreshold.toFixed(2)}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.1}
                    max={0.9}
                    step={0.05}
                    aria-label="Decision threshold slider"
                    value={decisionThreshold}
                    onChange={(e) => setDecisionThreshold(parseFloat(e.target.value))}
                    className="w-full accent-[#00BFA5]"
                  />
                </div>

                <div className="flex flex-wrap items-center gap-3">
                  <label
                    htmlFor="sup-random-seed"
                    className="font-mono text-[10px] uppercase text-text-secondary shrink-0"
                  >
                    Random Seed
                  </label>
                  <input
                    id="sup-random-seed"
                    type="number"
                    min={0}
                    max={99999}
                    value={randomSeed}
                    onChange={(e) => setRandomSeed(parseInt(e.target.value, 10) || 42)}
                    className="aml-input font-mono w-28"
                  />
                  <span className="text-[11px] text-text-secondary">
                    Ensures reproducible splits and tree initialization.
                  </span>
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
                {(catalog?.models || []).map((m) => {
                  const active = selectedModelIds.includes(m.model_id);
                  return (
                    <label
                      key={m.model_id}
                      className={`p-3.5 rounded-sm border cursor-pointer transition-colors space-y-1.5 ${
                        active
                          ? 'border-teal bg-teal/12'
                          : 'border-border bg-surface-elevated hover:border-teal/50'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-semibold text-xs text-text-primary flex items-center gap-1.5">
                          <Cpu className="w-3.5 h-3.5 text-teal shrink-0" aria-hidden="true" />
                          <span>{m.display_name}</span>
                        </span>
                        <input
                          type="checkbox"
                          checked={active}
                          onChange={() => toggleModelSelection(m.model_id)}
                          className="accent-[#00BFA5]"
                        />
                      </div>
                      <div className="font-mono text-[10px] text-cyan">{m.family}</div>
                      <p className="text-[11px] text-text-secondary leading-snug">{m.description}</p>
                    </label>
                  );
                })}
              </div>

              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pt-3 border-t border-border-subtle">
                <Button
                  variant="primary"
                  size="md"
                  loading={isTrainingBusy}
                  loadingText="Training Supervised Models..."
                  disabled={!inspection?.target_is_valid}
                  leftIcon={
                    isTrainingBusy ? (
                      <RefreshCw className="w-4 h-4 animate-spin" aria-hidden="true" />
                    ) : (
                      <Play className="w-4 h-4" aria-hidden="true" />
                    )
                  }
                  onClick={handleStartTraining}
                >
                  Train &amp; Compare Supervised Models
                </Button>

                {activeRun && (
                  <div className="flex-1 max-w-xl space-y-1.5" role="status" aria-live="polite">
                    <div className="flex items-center justify-between font-mono text-[11px]">
                      <span className="text-text-primary">{activeRun.current_stage}</span>
                      <span className="text-teal font-semibold tabular-nums">
                        {activeRun.progress_pct}%
                      </span>
                    </div>
                    <div className="w-full h-2 bg-sidebar rounded-sm overflow-hidden border border-border">
                      <div
                        className="h-full bg-teal transition-all duration-300"
                        style={{ width: `${activeRun.progress_pct}%` }}
                      />
                    </div>
                  </div>
                )}
              </div>
            </div>
          </SectionCard>

          {/* Stage 5: Evaluation Results & Plain-Language Explanations */}
          {completedResult && (
            <div className="space-y-6">
              {/* Winner Summary & Distinct Context Breakdown */}
              <SectionCard
                eyebrow={`Stage 5 // Experimental Summary · Run ${completedResult.run_id}`}
                title={`Top Model (PR-AUC): ${completedResult.best_model_name}`}
                actions={
                  <div className="flex flex-wrap gap-2">
                    <Badge variant="MEDIUM" label="Experimental Only · Non-Production" />
                    <Badge
                      variant="UNDER_REVIEW"
                      label={`Split: ${completedResult.split_strategy}`}
                    />
                  </div>
                }
              >
                <div className="space-y-4">
                  <p className="text-xs text-text-primary leading-relaxed">
                    {completedResult.comparison_narrative}
                  </p>

                  {/* Explicitly Distinguish Train / Held-Out Test / Demo Context */}
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-[11px] font-mono">
                    <div className="p-3 rounded-sm bg-sidebar border border-border">
                      <span className="text-teal font-semibold uppercase block">
                        Training Split (Fitted Preprocessor)
                      </span>
                      <span className="text-text-primary block mt-1 tabular-nums">
                        {completedResult.train_rows.toLocaleString()} rows ({completedResult.train_class_counts.fraud} fraud / {completedResult.train_class_counts.genuine.toLocaleString()} genuine)
                      </span>
                      <span className="text-text-secondary block mt-0.5">
                        {completedResult.preprocessor_fit_scope}
                      </span>
                    </div>
                    <div className="p-3 rounded-sm bg-sidebar border border-border">
                      <span className="text-cyan font-semibold uppercase block">
                        Internal Validation / Test Split
                      </span>
                      <span className="text-text-primary block mt-1 tabular-nums">
                        {completedResult.test_rows.toLocaleString()} rows ({completedResult.test_class_counts.fraud} fraud / {completedResult.test_class_counts.genuine.toLocaleString()} genuine)
                      </span>
                      <span className="text-text-secondary block mt-0.5">
                        {completedResult.split_note}
                      </span>
                    </div>
                    <div className="p-3 rounded-sm bg-sidebar border border-border">
                      <span className="text-amber font-semibold uppercase block">
                        Dataset Scope &amp; Provenance
                      </span>
                      <span className="text-text-primary block mt-1">
                        {completedResult.dataset_name} ({completedResult.source_type})
                      </span>
                      <span className="text-text-secondary block mt-0.5">
                        Demo/experimental results only; sealed Stage 8 holdouts excluded.
                      </span>
                    </div>
                  </div>
                </div>
              </SectionCard>

              {/* Model Comparison Table */}
              <SectionCard
                noPadding
                eyebrow="Model Performance Matrix"
                title={`Internal Held-Out Test Metrics (Target: ${completedResult.target_column})`}
                description="Click any model row to inspect its confusion matrix, top learned features, and plain-language summary below."
                actions={
                  <span className="font-mono text-[10px] text-text-secondary">
                    Threshold {completedResult.decision_threshold.toFixed(2)} · Weights{' '}
                    {completedResult.imbalance_strategy}
                  </span>
                }
              >
                <DataTable
                  columns={comparisonColumns}
                  data={completedResult.models}
                  keyExtractor={(m) => m.model_id}
                  onRowClick={(m) => setSelectedDetailModelId(m.model_id)}
                  caption="Supervised model evaluation comparison"
                  className="border-0 shadow-none rounded-none"
                />
              </SectionCard>

              {/* Charts: Bar Comparison & PR/ROC Curves */}
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
                <SectionCard
                  className="lg:col-span-6"
                  eyebrow="Comparative Scores"
                  title="Model Performance Comparison (%)"
                >
                  <div className="h-72">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={barComparisonData}
                        margin={{ top: 10, right: 15, left: 0, bottom: 10 }}
                      >
                        <CartesianGrid strokeDasharray="2 2" stroke="#243C52" />
                        <XAxis dataKey="name" stroke="#8FA3B8" fontSize={10} fontFamily="monospace" />
                        <YAxis
                          domain={[0, 100]}
                          stroke="#8FA3B8"
                          fontSize={10}
                          fontFamily="monospace"
                        />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: '#0B1B2B',
                            borderColor: '#243C52',
                            fontSize: '11px',
                            color: '#EAF0F5',
                          }}
                        />
                        <Legend wrapperStyle={{ fontSize: '10px', fontFamily: 'monospace' }} />
                        <Bar dataKey="PR-AUC" fill="#00BFA5" radius={[2, 2, 0, 0]} />
                        <Bar dataKey="ROC-AUC" fill="#22B8CF" radius={[2, 2, 0, 0]} />
                        <Bar dataKey="F1" fill="#F0A44B" radius={[2, 2, 0, 0]} />
                        <Bar dataKey="Precision" fill="#EAF0F5" radius={[2, 2, 0, 0]} />
                        <Bar dataKey="Recall" fill="#EF5350" radius={[2, 2, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </SectionCard>

                <SectionCard
                  className="lg:col-span-6"
                  eyebrow="Threshold Sweep Curves"
                  title={
                    activeCurveTab === 'pr'
                      ? 'Precision-Recall Curve Comparison'
                      : 'ROC Curve Comparison'
                  }
                  actions={
                    <div className="flex rounded-sm bg-surface-elevated p-0.5 border border-border font-mono text-[10px]">
                      <button
                        type="button"
                        onClick={() => setActiveCurveTab('pr')}
                        className={`px-2.5 py-1 rounded-sm transition-colors ${
                          activeCurveTab === 'pr'
                            ? 'bg-teal text-canvas font-semibold'
                            : 'text-text-secondary hover:text-text-primary'
                        }`}
                      >
                        PR Curve
                      </button>
                      <button
                        type="button"
                        onClick={() => setActiveCurveTab('roc')}
                        className={`px-2.5 py-1 rounded-sm transition-colors ${
                          activeCurveTab === 'roc'
                            ? 'bg-cyan text-canvas font-semibold'
                            : 'text-text-secondary hover:text-text-primary'
                        }`}
                      >
                        ROC Curve
                      </button>
                    </div>
                  }
                >
                  <div className="h-72">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart margin={{ top: 8, right: 15, left: 0, bottom: 24 }}>
                        <CartesianGrid strokeDasharray="2 2" stroke="#243C52" />
                        <XAxis
                          type="number"
                          dataKey="x"
                          domain={[0, 1]}
                          stroke="#8FA3B8"
                          fontSize={10}
                          fontFamily="monospace"
                          label={{
                            value: activeCurveTab === 'pr' ? 'Recall' : 'False Positive Rate',
                            position: 'insideBottom',
                            offset: -12,
                            fill: '#8FA3B8',
                            fontSize: 10,
                          }}
                        />
                        <YAxis
                          type="number"
                          dataKey="y"
                          domain={[0, 1]}
                          stroke="#8FA3B8"
                          fontSize={10}
                          fontFamily="monospace"
                        />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: '#0B1B2B',
                            borderColor: '#243C52',
                            fontSize: '11px',
                            color: '#EAF0F5',
                          }}
                        />
                        <Legend
                          verticalAlign="top"
                          height={28}
                          wrapperStyle={{
                            fontSize: '10px',
                            fontFamily: 'monospace',
                            paddingBottom: '6px',
                          }}
                        />
                        {completedResult.models.map((m) => (
                          <Line
                            key={m.model_id}
                            data={activeCurveTab === 'pr' ? m.pr_curve : m.roc_curve}
                            type="monotone"
                            dataKey="y"
                            name={m.display_name.replace(' Classifier', '')}
                            stroke={MODEL_COLORS[m.model_id] || '#00BFA5'}
                            strokeWidth={2}
                            dot={false}
                          />
                        ))}
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </SectionCard>
              </div>

              {/* Per-Model Confusion Matrix & Feature Signals */}
              {activeDetailModel && (
                <SectionCard
                  eyebrow="Detailed Model Diagnosis"
                  title={`${activeDetailModel.display_name} (${activeDetailModel.family})`}
                  actions={
                    <div className="flex flex-wrap gap-1.5 font-mono text-[10px]">
                      {completedResult.models.map((m) => (
                        <Button
                          key={m.model_id}
                          size="sm"
                          variant={
                            m.model_id === activeDetailModel.model_id ? 'primary' : 'secondary'
                          }
                          onClick={() => setSelectedDetailModelId(m.model_id)}
                        >
                          {m.display_name.replace(' Classifier', '')}
                        </Button>
                      ))}
                    </div>
                  }
                >
                  <div className="space-y-4">
                    <div className="p-3.5 rounded-sm bg-sidebar border border-teal/30 text-xs text-text-primary leading-relaxed">
                      {activeDetailModel.plain_english_summary}{' '}
                      <span className="font-mono text-[11px] text-cyan">
                        (Peak F1 on PR curve:{' '}
                        {(activeDetailModel.metrics.best_f1_score * 100).toFixed(1)}% at threshold{' '}
                        {activeDetailModel.metrics.best_f1_threshold.toFixed(2)}.)
                      </span>
                    </div>

                    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
                      <div className="lg:col-span-5 space-y-2">
                        <h4 className="font-mono text-[11px] uppercase text-text-secondary">
                          Confusion Matrix (Held-Out Test Split, N=
                          {completedResult.test_rows.toLocaleString()})
                        </h4>
                        <div className="grid grid-cols-2 gap-2 font-mono text-xs">
                          <div className="p-3 rounded-sm bg-teal/10 border border-teal/35">
                            <span className="text-[10px] text-teal block">True Negative (TN)</span>
                            <span className="text-xl font-bold text-text-primary tabular-nums">
                              {activeDetailModel.confusion_matrix.tn.toLocaleString()}
                            </span>
                            <span className="text-[10px] text-text-secondary block">
                              Genuine cleared
                            </span>
                          </div>
                          <div className="p-3 rounded-sm bg-amber/10 border border-amber/35">
                            <span className="text-[10px] text-amber block">False Positive (FP)</span>
                            <span className="text-xl font-bold text-text-primary tabular-nums">
                              {activeDetailModel.confusion_matrix.fp.toLocaleString()}
                            </span>
                            <span className="text-[10px] text-text-secondary block">
                              False alarms
                            </span>
                          </div>
                          <div className="p-3 rounded-sm bg-fraud/10 border border-fraud/35">
                            <span className="text-[10px] text-fraud block">False Negative (FN)</span>
                            <span className="text-xl font-bold text-text-primary tabular-nums">
                              {activeDetailModel.confusion_matrix.fn.toLocaleString()}
                            </span>
                            <span className="text-[10px] text-text-secondary block">
                              Missed fraud
                            </span>
                          </div>
                          <div className="p-3 rounded-sm bg-cyan/10 border border-cyan/35">
                            <span className="text-[10px] text-cyan block">True Positive (TP)</span>
                            <span className="text-xl font-bold text-text-primary tabular-nums">
                              {activeDetailModel.confusion_matrix.tp.toLocaleString()}
                            </span>
                            <span className="text-[10px] text-text-secondary block">
                              Fraud caught
                            </span>
                          </div>
                        </div>
                      </div>

                      <div className="lg:col-span-7 space-y-2">
                        <h4 className="font-mono text-[11px] uppercase text-text-secondary">
                          Top Learned Feature Signals ({activeDetailModel.display_name})
                        </h4>
                        <div className="space-y-1.5 bg-sidebar border border-border rounded-sm p-3.5">
                          {activeDetailModel.top_features.length === 0 ? (
                            <p className="text-xs font-mono text-text-secondary">
                              No feature weights reported.
                            </p>
                          ) : (
                            activeDetailModel.top_features.slice(0, 8).map((feat) => (
                              <div
                                key={feat.feature_name}
                                className="space-y-0.5 font-mono text-[11px]"
                              >
                                <div className="flex justify-between text-text-primary">
                                  <span className="truncate">{feat.feature_name}</span>
                                  <span className="text-teal tabular-nums">
                                    {feat.normalized_pct.toFixed(1)}%
                                  </span>
                                </div>
                                <div className="w-full h-1.5 bg-surface-elevated rounded-sm overflow-hidden">
                                  <div
                                    className="h-full bg-teal"
                                    style={{
                                      width: `${Math.min(100, feat.normalized_pct * 2.5)}%`,
                                    }}
                                  />
                                </div>
                              </div>
                            ))
                          )}
                        </div>
                      </div>
                    </div>
                  </div>
                </SectionCard>
              )}

              {/* Plain-Language Metric Glossary */}
              <SectionCard
                eyebrow="Plain-Language Evaluation Guide"
                title="Understanding Supervised Classification Metrics"
              >
                <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
                  <div className="p-3 rounded-sm bg-surface-elevated border border-border space-y-1">
                    <span className="font-mono text-[10px] font-semibold uppercase text-teal block">
                      PR-AUC vs. ROC-AUC
                    </span>
                    <p className="text-[11px] text-text-secondary leading-relaxed">
                      <strong className="text-text-primary">PR-AUC</strong> focuses specifically on rare fraud detection precision across thresholds, whereas <strong className="text-text-primary">ROC-AUC</strong> can look optimistically high when 98% of transactions are genuine.
                    </p>
                  </div>
                  <div className="p-3 rounded-sm bg-surface-elevated border border-border space-y-1">
                    <span className="font-mono text-[10px] font-semibold uppercase text-cyan block">
                      Precision vs. Recall
                    </span>
                    <p className="text-[11px] text-text-secondary leading-relaxed">
                      <strong className="text-text-primary">Precision</strong> tracks what fraction of flagged transactions were genuinely fraud (low customer friction); <strong className="text-text-primary">Recall</strong> tracks what fraction of all true fraud was caught.
                    </p>
                  </div>
                  <div className="p-3 rounded-sm bg-surface-elevated border border-border space-y-1">
                    <span className="font-mono text-[10px] font-semibold uppercase text-amber block">
                      F1-Score &amp; Confusion Matrix
                    </span>
                    <p className="text-[11px] text-text-secondary leading-relaxed">
                      <strong className="text-text-primary">F1-Score</strong> balances Precision and Recall at the selected threshold. The confusion matrix breaks outcomes into exact TP, FP, FN, and TN transaction counts.
                    </p>
                  </div>
                </div>
              </SectionCard>
            </div>
          )}
        </>
      )}
    </div>
  );
};
