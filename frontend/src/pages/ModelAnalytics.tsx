import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  Activity,
  Award,
  Cpu,
  Database,
  FlaskConical,
  Info,
  Layers,
  RefreshCw,
  ShieldCheck,
  Sliders,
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

import { analyticsService } from '../services/analyticsService';
import { extractErrorMessage } from '../services/api';
import { modelService } from '../services/modelService';
import { supervisedService } from '../services/supervisedService';
import {
  STAGE7_SWEEP_CURVES,
  STAGE8_DATASET_META,
  STAGE8_EVALUATION_METRICS,
  type Stage8ModelMetric,
} from '../data/historicalBenchmarks';
import type {
  AnalyticsSummaryResponse,
  HealthResponse,
  ModelInfoItem,
  ModelListResponse,
  SupervisedModelResult,
  SupervisedRunResult,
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

type AnalyticsTab = 'frozen_benchmarks' | 'lab_experiments' | 'live_telemetry';
type SweepViewMode = 'threshold' | 'pr_curve';

interface RegistryRow extends ModelInfoItem {
  is_loaded: boolean;
  stage8?: Stage8ModelMetric;
}

const CHART_TOOLTIP_STYLE = {
  backgroundColor: '#0B1B2B',
  borderColor: '#243C52',
  fontSize: '11px',
  color: '#EAF0F5',
  borderRadius: '2px',
};

const MODEL_COLORS: Record<string, string> = {
  logistic_regression: '#8FA3B8',
  decision_tree: '#F0A44B',
  lightgbm: '#00BFA5',
  xgboost: '#22B8CF',
  catboost: '#EF5350',
};

export const ModelAnalytics: React.FC = () => {
  const navigate = useNavigate();
  const { addToast } = useToast();

  const [activeTab, setActiveTab] = useState<AnalyticsTab>('frozen_benchmarks');
  const [sweepMode, setSweepMode] = useState<SweepViewMode>('threshold');

  const [modelData, setModelData] = useState<ModelListResponse | null>(null);
  const [healthData, setHealthData] = useState<HealthResponse | null>(null);
  const [liveSummary, setLiveSummary] = useState<AnalyticsSummaryResponse | null>(null);
  const [labRuns, setLabRuns] = useState<SupervisedRunSummaryItem[]>([]);
  const [selectedLabRunId, setSelectedLabRunId] = useState<string>('');
  const [labRunDetail, setLabRunDetail] = useState<SupervisedRunResult | null>(null);
  const [selectedLabModelId, setSelectedLabModelId] = useState<string>('');
  const [loadingLabRun, setLoadingLabRun] = useState<boolean>(false);

  const [loading, setLoading] = useState<boolean>(true);
  const [refreshing, setRefreshing] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedModelId, setSelectedModelId] = useState<string>('optimized_lightgbm_app');

  const loadAnalyticsData = useCallback(async (isManualRefresh = false) => {
    if (isManualRefresh) {
      setRefreshing(true);
    } else {
      setLoading(true);
    }
    setError(null);

    try {
      const [modelsRes, healthRes, summaryRes, runsRes] = await Promise.allSettled([
        modelService.listModels(),
        analyticsService.getHealth(),
        analyticsService.getAnalyticsSummary(),
        supervisedService.listRuns(),
      ]);

      if (modelsRes.status === 'fulfilled') {
        setModelData(modelsRes.value);
      } else {
        setError(extractErrorMessage(modelsRes.reason) || 'Failed to retrieve model registry.');
      }

      if (healthRes.status === 'fulfilled') {
        setHealthData(healthRes.value);
      }

      if (summaryRes.status === 'fulfilled') {
        setLiveSummary(summaryRes.value);
      }

      if (runsRes.status === 'fulfilled') {
        setLabRuns(runsRes.value.runs || []);
        if ((runsRes.value.runs || []).length > 0 && !selectedLabRunId) {
          setSelectedLabRunId(runsRes.value.runs[0].run_id);
        }
      }

      if (isManualRefresh && modelsRes.status === 'fulfilled') {
        addToast({
          title: 'Model telemetry refreshed',
          message: 'Registry metadata, runtime load state, and run summaries updated.',
          variant: 'success',
        });
      }
    } catch (err) {
      setError(extractErrorMessage(err) || 'Failed to load model analytics data.');
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }, [addToast, selectedLabRunId]);

  useEffect(() => {
    loadAnalyticsData(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!selectedLabRunId) {
      setLabRunDetail(null);
      setSelectedLabModelId('');
      return;
    }
    let cancelled = false;
    const fetchDetail = async () => {
      setLoadingLabRun(true);
      try {
        const res = await supervisedService.getRunStatus(selectedLabRunId);
        if (!cancelled && res.result) {
          setLabRunDetail(res.result);
          setSelectedLabModelId(
            res.result.best_model_id || res.result.models[0]?.model_id || ''
          );
        }
      } catch {
        if (!cancelled) {
          setLabRunDetail(null);
        }
      } finally {
        if (!cancelled) {
          setLoadingLabRun(false);
        }
      }
    };
    fetchDetail();
    return () => {
      cancelled = true;
    };
  }, [selectedLabRunId]);

  const loadedModelIds = useMemo(
    () => new Set(healthData?.loaded_model_ids || []),
    [healthData]
  );

  const lgbStage8 = useMemo(
    () => STAGE8_EVALUATION_METRICS.find((m) => m.model_id === 'optimized_lightgbm_app')!,
    []
  );
  const catStage8 = useMemo(
    () => STAGE8_EVALUATION_METRICS.find((m) => m.model_id === 'optimized_catboost_combined')!,
    []
  );
  const activeStage8 = useMemo(
    () =>
      STAGE8_EVALUATION_METRICS.find((m) => m.model_id === selectedModelId) || lgbStage8,
    [selectedModelId, lgbStage8]
  );

  const registryRows = useMemo<RegistryRow[]>(() => {
    const models = modelData?.models || [];
    return models.map((m) => ({
      ...m,
      is_loaded: loadedModelIds.has(m.model_id),
      stage8: STAGE8_EVALUATION_METRICS.find((s) => s.model_id === m.model_id),
    }));
  }, [modelData, loadedModelIds]);

  const combinedSweepData = useMemo(
    () =>
      STAGE7_SWEEP_CURVES.lgb_app.map((pt, i) => ({
        threshold: pt.threshold,
        lgb_precision: Number((pt.precision * 100).toFixed(2)),
        lgb_recall: Number((pt.recall * 100).toFixed(2)),
        lgb_f1: Number((pt.f1 * 100).toFixed(2)),
        lgb_loss: pt.loss,
        cat_precision: Number(
          ((STAGE7_SWEEP_CURVES.cat_comb[i]?.precision ?? 1) * 100).toFixed(2)
        ),
        cat_recall: Number(
          ((STAGE7_SWEEP_CURVES.cat_comb[i]?.recall ?? 1) * 100).toFixed(2)
        ),
        cat_f1: Number(((STAGE7_SWEEP_CURVES.cat_comb[i]?.f1 ?? 1) * 100).toFixed(2)),
        cat_loss: STAGE7_SWEEP_CURVES.cat_comb[i]?.loss ?? 0,
      })),
    []
  );

  const prCurveComparisonData = useMemo(() => {
    return STAGE7_SWEEP_CURVES.lgb_app.map((pt, i) => ({
      recall: Number((pt.recall * 100).toFixed(2)),
      lgb_precision: Number((pt.precision * 100).toFixed(2)),
      cat_precision: Number(
        ((STAGE7_SWEEP_CURVES.cat_comb[i]?.precision ?? 1) * 100).toFixed(2)
      ),
      threshold_note: `t=${pt.threshold.toFixed(2)}`,
    }));
  }, []);

  const aucBarData = useMemo(
    () =>
      STAGE8_EVALUATION_METRICS.map((m) => ({
        name: m.model_configuration
          .replace('Optimized ', '')
          .replace('Application-Only', 'App')
          .replace('Combined', 'Comb'),
        pr_auc: Number((m.pr_auc * 100).toFixed(3)),
        roc_auc: Number((m.roc_auc * 100).toFixed(3)),
      })),
    []
  );

  const calibrationBarData = useMemo(
    () =>
      STAGE8_EVALUATION_METRICS.map((m) => ({
        name: m.model_configuration
          .replace('Optimized ', '')
          .replace('Application-Only', 'App')
          .replace('Combined', 'Comb'),
        brier_score: Number(m.brier_score_calibrated.toFixed(6)),
        ece: Number(m.ece_calibrated.toFixed(6)),
      })),
    []
  );

  const selectedLabModel = useMemo<SupervisedModelResult | null>(() => {
    if (!labRunDetail || labRunDetail.models.length === 0) return null;
    return (
      labRunDetail.models.find((m) => m.model_id === selectedLabModelId) ||
      labRunDetail.models[0]
    );
  }, [labRunDetail, selectedLabModelId]);

  const registryColumns: DataTableColumn<RegistryRow>[] = [
    {
      key: 'model_id',
      header: 'Checkpoint Identifier',
      render: (m) => (
        <div className="space-y-0.5">
          <div className="flex items-center gap-2">
            <span className="font-mono font-medium text-text-primary">{m.model_id}</span>
            {m.is_default && <Badge variant="GENUINE" label="Default" />}
          </div>
          <span className="text-[11px] text-text-secondary block">{m.name}</span>
        </div>
      ),
    },
    {
      key: 'runtime_status',
      header: 'Runtime State',
      render: (m) =>
        m.is_loaded ? (
          <Badge variant="RESOLVED" label="Loaded" />
        ) : (
          <Badge variant="MEDIUM" label="Standby" />
        ),
    },
    {
      key: 'feature_scope',
      header: 'Feature Scope',
      render: (m) => (
        <span className="text-xs text-text-secondary capitalize">
          {m.feature_group.replace(/_/g, ' ')} ({m.feature_count})
        </span>
      ),
    },
    {
      key: 'threshold',
      header: 'Operating t*',
      align: 'right',
      render: (m) => (
        <span className="font-mono text-amber font-semibold">
          t* = {m.operating_threshold.toFixed(4)}
        </span>
      ),
    },
    {
      key: 'calibrator',
      header: 'Calibrator',
      render: (m) => (
        <span className="font-mono text-[11px] text-text-secondary">{m.calibrator}</span>
      ),
    },
    {
      key: 'stage8_pr_auc',
      header: 'Stage 8 PR-AUC',
      align: 'right',
      render: (m) => (
        <span className="font-mono text-teal font-semibold">
          {m.stage8 ? m.stage8.pr_auc.toFixed(6) : '—'}
        </span>
      ),
    },
    {
      key: 'tier',
      header: 'Tier',
      render: (m) => (
        <span className="font-mono text-[11px] text-cyan">{m.tier}</span>
      ),
    },
  ];

  const calibrationColumns: DataTableColumn<Stage8ModelMetric>[] = [
    {
      key: 'model',
      header: 'Frozen Checkpoint',
      render: (m) => (
        <div>
          <span className="font-medium text-text-primary block">{m.model_configuration}</span>
          <span className="font-mono text-[10px] text-text-secondary">{m.model_id}</span>
        </div>
      ),
    },
    {
      key: 'brier',
      header: 'Brier Score',
      align: 'right',
      render: (m) => (
        <span className="font-mono text-teal">{m.brier_score_calibrated.toFixed(6)}</span>
      ),
    },
    {
      key: 'ece',
      header: 'ECE (Calibrated)',
      align: 'right',
      render: (m) => (
        <span className="font-mono text-cyan">{m.ece_calibrated.toFixed(6)}</span>
      ),
    },
    {
      key: 'f1',
      header: 'F1-Score',
      align: 'right',
      render: (m) => (
        <span className="font-mono text-text-primary">{(m.f1_score * 100).toFixed(2)}%</span>
      ),
    },
    {
      key: 'latency',
      header: 'Latency / Txn',
      align: 'right',
      render: (m) => (
        <span className="font-mono text-text-secondary">
          {m.latency_per_txn_ms.toFixed(3)} ms
        </span>
      ),
    },
    {
      key: 'loss',
      header: 'Stage 8 Financial Loss',
      align: 'right',
      render: (m) => (
        <span className="font-mono text-amber">
          ₹{m.financial_loss_inr.toLocaleString()}
        </span>
      ),
    },
  ];

  const livePredictionRatePct = liveSummary
    ? Number(liveSummary.fraud_prediction_percentage || 0).toFixed(2)
    : '0.00';

  return (
    <div className="space-y-6">
      <PageHeader
        title="Model Governance & Performance Analytics"
        description="Frozen Stage 6–8 production checkpoints, Platt probability calibration, threshold optimization curves, isolated lab experiments, and runtime engine telemetry."
        eyebrow="Machine Learning Intelligence"
        breadcrumbs={[
          { label: 'Command Center', to: '/dashboard' },
          { label: 'Model Analytics' },
        ]}
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <Button
              variant="secondary"
              size="sm"
              loading={refreshing}
              leftIcon={<RefreshCw className="w-3.5 h-3.5" />}
              onClick={() => loadAnalyticsData(true)}
            >
              Refresh Status
            </Button>
          </div>
        }
      />

      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

      {/* Strict Data Provenance Separation Switcher */}
      <div className="flex flex-wrap items-center justify-between gap-3 p-2 bg-surface border border-border rounded-sm">
        <div
          className="flex flex-wrap items-center gap-1.5"
          role="tablist"
          aria-label="Evaluation context separation tabs"
        >
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'frozen_benchmarks'}
            onClick={() => setActiveTab('frozen_benchmarks')}
            className={`px-3 py-2 rounded-sm text-xs font-medium inline-flex items-center gap-2 transition ${
              activeTab === 'frozen_benchmarks'
                ? 'bg-teal text-canvas font-semibold'
                : 'text-text-secondary hover:text-text-primary hover:bg-surface-elevated'
            }`}
          >
            <ShieldCheck className="w-3.5 h-3.5" />
            Frozen Production Evaluation (Stage 7–8)
          </button>

          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'lab_experiments'}
            onClick={() => setActiveTab('lab_experiments')}
            className={`px-3 py-2 rounded-sm text-xs font-medium inline-flex items-center gap-2 transition ${
              activeTab === 'lab_experiments'
                ? 'bg-cyan text-canvas font-semibold'
                : 'text-text-secondary hover:text-text-primary hover:bg-surface-elevated'
            }`}
          >
            <FlaskConical className="w-3.5 h-3.5" />
            Isolated Lab Runs ({labRuns.length})
          </button>

          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'live_telemetry'}
            onClick={() => setActiveTab('live_telemetry')}
            className={`px-3 py-2 rounded-sm text-xs font-medium inline-flex items-center gap-2 transition ${
              activeTab === 'live_telemetry'
                ? 'bg-amber text-canvas font-semibold'
                : 'text-text-secondary hover:text-text-primary hover:bg-surface-elevated'
            }`}
          >
            <Database className="w-3.5 h-3.5" />
            PostgreSQL Operational Demo Volume
          </button>
        </div>

        <div className="flex items-center gap-2 px-2">
          <span className="text-[10px] font-mono uppercase tracking-wider text-text-secondary">
            Serving Engine:
          </span>
          <Badge
            variant={healthData?.status === 'healthy' ? 'RESOLVED' : 'MEDIUM'}
            label={
              healthData
                ? `${healthData.models_loaded}/6 Checkpoints Loaded`
                : 'Checking Runtime'
            }
          />
        </div>
      </div>

      {loading ? (
        <div className="space-y-6">
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
            <SkeletonMetricCard />
            <SkeletonMetricCard />
            <SkeletonMetricCard />
            <SkeletonMetricCard />
          </div>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <SkeletonCard />
            <SkeletonCard />
          </div>
        </div>
      ) : (
        <>
          {/* ============================================================== */}
          {/* TAB 1: FROZEN PRODUCTION EVALUATION (STAGE 7 & STAGE 8)        */}
          {/* ============================================================== */}
          {activeTab === 'frozen_benchmarks' && (
            <div className="space-y-6">
              {/* Explicit Historical Provenance Separation Notice */}
              <div className="rounded-sm border border-amber/35 bg-amber/10 p-4 text-xs flex items-start gap-3">
                <Info className="w-5 h-5 text-amber shrink-0 mt-0.5" />
                <div className="space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <h4 className="font-mono text-[11px] font-semibold text-amber uppercase tracking-wider">
                      Data Context: Frozen Offline Evaluation Artifacts (Never Mixed With Live DB or Lab Runs)
                    </h4>
                  </div>
                  <p className="text-text-secondary leading-relaxed">
                    Metrics below are pinned to{' '}
                    <strong className="text-text-primary">
                      {STAGE8_DATASET_META.datasetLabel} (N ={' '}
                      {STAGE8_DATASET_META.totalSamples.toLocaleString()}:{' '}
                      {STAGE8_DATASET_META.fraudCount} fraud /{' '}
                      {STAGE8_DATASET_META.genuineCount.toLocaleString()} genuine,{' '}
                      {STAGE8_DATASET_META.prevalencePct.toFixed(1)}% prevalence)
                    </strong>{' '}
                    and{' '}
                    <strong className="text-text-primary">
                      Stage 7 OOF Temporal Validation (N ={' '}
                      {STAGE8_DATASET_META.oofValidationTotal.toLocaleString()}:{' '}
                      {STAGE8_DATASET_META.oofFraudCount.toLocaleString()} fraud /{' '}
                      {STAGE8_DATASET_META.oofGenuineCount.toLocaleString()} genuine)
                    </strong>
                    . Runtime engine loading status is queried live from FastAPI{' '}
                    <code className="font-mono text-cyan">/api/v1/health</code>.
                  </p>
                </div>
              </div>

              {/* Runtime Overview Strip */}
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
                <StatCard
                  title="Production Models Loaded"
                  value={
                    healthData
                      ? `${healthData.models_loaded} / ${modelData?.total_models_available ?? 6}`
                      : '—'
                  }
                  subtitle={
                    healthData?.status === 'healthy'
                      ? 'Inference runtime active'
                      : 'Check backend runtime'
                  }
                  icon={Cpu}
                  accentColor="teal"
                />
                <StatCard
                  title="Default Threshold (LGBM App)"
                  value="t* = 0.1600"
                  subtitle="Platt sigmoid calibrated operating point"
                  icon={Sliders}
                  accentColor="amber"
                />
                <StatCard
                  title="Combined Champion (CatBoost)"
                  value="t* = 0.9500"
                  subtitle={`PR-AUC ${catStage8.pr_auc.toFixed(6)} · 95 features`}
                  icon={Award}
                  accentColor="cyan"
                />
                <StatCard
                  title="Stage 8 Test Holdout Cohort"
                  value={STAGE8_DATASET_META.totalSamples.toLocaleString()}
                  subtitle={`${STAGE8_DATASET_META.fraudCount} fraud cases (2.0% base rate)`}
                  icon={ShieldCheck}
                  accentColor="teal"
                />
              </div>

              {/* Dual Champion Summary Cards */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
                <div className="bg-surface border border-border border-l-4 border-l-teal rounded-sm p-5">
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div>
                      <div className="flex flex-wrap items-center gap-2">
                        <Badge variant="GENUINE" label="Application Deployment Champion" />
                        <Badge
                          variant={
                            loadedModelIds.has('optimized_lightgbm_app') ? 'RESOLVED' : 'MEDIUM'
                          }
                          label={
                            loadedModelIds.has('optimized_lightgbm_app') ? 'Loaded' : 'Standby'
                          }
                        />
                      </div>
                      <h2 className="text-lg font-bold text-text-primary mt-2">
                        LightGBM (Application-Only)
                      </h2>
                      <p className="text-xs font-mono text-text-secondary">
                        optimized_lightgbm_app · 93 client features · No network dependency
                      </p>
                    </div>
                    <div className="text-right font-mono">
                      <p className="text-[10px] uppercase text-text-secondary">Stage 8 PR-AUC</p>
                      <p className="text-2xl font-bold text-teal">
                        {lgbStage8.pr_auc.toFixed(6)}
                      </p>
                    </div>
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 mt-4 pt-3 border-t border-border text-xs font-mono">
                    <div>
                      <span className="text-[10px] text-text-secondary block">ROC-AUC</span>
                      <strong className="text-text-primary">{lgbStage8.roc_auc.toFixed(6)}</strong>
                    </div>
                    <div>
                      <span className="text-[10px] text-text-secondary block">Threshold t*</span>
                      <strong className="text-amber">0.1600</strong>
                    </div>
                    <div>
                      <span className="text-[10px] text-text-secondary block">Recall @ t*</span>
                      <strong className="text-teal">
                        {(lgbStage8.recall * 100).toFixed(2)}%
                      </strong>
                    </div>
                    <div>
                      <span className="text-[10px] text-text-secondary block">Stage 8 Loss</span>
                      <strong className="text-text-primary">
                        ₹{lgbStage8.financial_loss_inr.toLocaleString()}
                      </strong>
                    </div>
                  </div>
                </div>

                <div className="bg-surface border border-border border-l-4 border-l-cyan rounded-sm p-5">
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div>
                      <div className="flex flex-wrap items-center gap-2">
                        <Badge variant="UNDER_REVIEW" label="Combined Research Champion" />
                        <Badge
                          variant={
                            loadedModelIds.has('optimized_catboost_combined')
                              ? 'RESOLVED'
                              : 'MEDIUM'
                          }
                          label={
                            loadedModelIds.has('optimized_catboost_combined')
                              ? 'Loaded'
                              : 'Standby'
                          }
                        />
                      </div>
                      <h2 className="text-lg font-bold text-text-primary mt-2">
                        CatBoost (Combined)
                      </h2>
                      <p className="text-xs font-mono text-text-secondary">
                        optimized_catboost_combined · 95 combined features · Includes network signals
                      </p>
                    </div>
                    <div className="text-right font-mono">
                      <p className="text-[10px] uppercase text-text-secondary">Stage 8 PR-AUC</p>
                      <p className="text-2xl font-bold text-cyan">
                        {catStage8.pr_auc.toFixed(6)}
                      </p>
                    </div>
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 mt-4 pt-3 border-t border-border text-xs font-mono">
                    <div>
                      <span className="text-[10px] text-text-secondary block">ROC-AUC</span>
                      <strong className="text-text-primary">{catStage8.roc_auc.toFixed(6)}</strong>
                    </div>
                    <div>
                      <span className="text-[10px] text-text-secondary block">Threshold t*</span>
                      <strong className="text-amber">0.9500</strong>
                    </div>
                    <div>
                      <span className="text-[10px] text-text-secondary block">Recall @ t*</span>
                      <strong className="text-cyan">
                        {(catStage8.recall * 100).toFixed(2)}%
                      </strong>
                    </div>
                    <div>
                      <span className="text-[10px] text-text-secondary block">Stage 8 Loss</span>
                      <strong className="text-text-primary">
                        ₹{catStage8.financial_loss_inr.toLocaleString()}
                      </strong>
                    </div>
                  </div>
                </div>
              </div>

              {/* Confusion Matrix + Stage 7 PR / Threshold Sweep */}
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
                <div className="lg:col-span-5">
                  <SectionCard
                    title="Confusion Matrix Inspector"
                    description="Stage 8 Holdout Split (N = 34,000 · 680 Fraud / 33,320 Genuine)"
                    eyebrow="Classification Matrix"
                    actions={
                      <select
                        value={selectedModelId}
                        onChange={(e) => setSelectedModelId(e.target.value)}
                        aria-label="Select model for confusion matrix"
                        className="bg-surface-elevated border border-border rounded-sm px-2.5 py-1.5 text-[11px] font-mono text-text-primary focus:outline-none focus:border-teal"
                      >
                        {STAGE8_EVALUATION_METRICS.map((m) => (
                          <option key={m.model_id} value={m.model_id}>
                            {m.model_configuration}
                          </option>
                        ))}
                      </select>
                    }
                  >
                    <div className="space-y-4">
                      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-text-secondary bg-surface-elevated/70 border border-border rounded-sm px-3 py-2">
                        <span>{activeStage8.operating_note}</span>
                        <span className="text-text-primary">
                          Precision {(activeStage8.precision * 100).toFixed(2)}% · Recall{' '}
                          {(activeStage8.recall * 100).toFixed(2)}%
                        </span>
                      </div>

                      <div className="grid grid-cols-2 gap-3 text-center font-mono">
                        <div className="p-4 rounded-sm bg-teal/10 border border-teal/35">
                          <span className="text-[10px] text-teal uppercase block">
                            True Negatives (TN)
                          </span>
                          <span className="text-2xl font-bold text-text-primary mt-1 block">
                            {activeStage8.tn.toLocaleString()}
                          </span>
                          <span className="text-[10px] text-text-secondary">Correctly Cleared</span>
                        </div>
                        <div className="p-4 rounded-sm bg-fraud/10 border border-fraud/35">
                          <span className="text-[10px] text-fraud uppercase block">
                            False Positives (FP)
                          </span>
                          <span className="text-2xl font-bold text-fraud mt-1 block">
                            {activeStage8.fp.toLocaleString()}
                          </span>
                          <span className="text-[10px] text-text-secondary">False Alarms</span>
                        </div>
                        <div className="p-4 rounded-sm bg-amber/10 border border-amber/35">
                          <span className="text-[10px] text-amber uppercase block">
                            False Negatives (FN)
                          </span>
                          <span className="text-2xl font-bold text-amber mt-1 block">
                            {activeStage8.fn.toLocaleString()}
                          </span>
                          <span className="text-[10px] text-text-secondary">Missed Fraud</span>
                        </div>
                        <div className="p-4 rounded-sm bg-cyan/10 border border-cyan/35">
                          <span className="text-[10px] text-cyan uppercase block">
                            True Positives (TP)
                          </span>
                          <span className="text-2xl font-bold text-cyan mt-1 block">
                            {activeStage8.tp.toLocaleString()}
                          </span>
                          <span className="text-[10px] text-text-secondary">Fraud Detected</span>
                        </div>
                      </div>

                      <div className="grid grid-cols-3 gap-2 pt-2 border-t border-border text-xs font-mono">
                        <div>
                          <span className="text-[10px] text-text-secondary block">F1-Score</span>
                          <strong className="text-text-primary">
                            {(activeStage8.f1_score * 100).toFixed(2)}%
                          </strong>
                        </div>
                        <div>
                          <span className="text-[10px] text-text-secondary block">Specificity</span>
                          <strong className="text-text-primary">
                            {(activeStage8.specificity * 100).toFixed(2)}%
                          </strong>
                        </div>
                        <div>
                          <span className="text-[10px] text-text-secondary block">Latency</span>
                          <strong className="text-text-primary">
                            {activeStage8.latency_per_txn_ms.toFixed(3)} ms
                          </strong>
                        </div>
                      </div>
                    </div>
                  </SectionCard>
                </div>

                <div className="lg:col-span-7">
                  <SectionCard
                    title={
                      sweepMode === 'threshold'
                        ? 'Precision & Recall vs. Decision Threshold (%)'
                        : 'Stage 7 Precision-Recall Curve (%)'
                    }
                    description="Stage 7 OOF Temporal Validation (N = 84,000)"
                    eyebrow="Threshold Optimization"
                    actions={
                      <div className="inline-flex rounded-sm border border-border bg-surface-elevated p-0.5">
                        <button
                          type="button"
                          onClick={() => setSweepMode('threshold')}
                          className={`px-2.5 py-1 text-[11px] font-mono rounded-sm transition ${
                            sweepMode === 'threshold'
                              ? 'bg-teal text-canvas font-semibold'
                              : 'text-text-secondary hover:text-text-primary'
                          }`}
                        >
                          Threshold Sweep
                        </button>
                        <button
                          type="button"
                          onClick={() => setSweepMode('pr_curve')}
                          className={`px-2.5 py-1 text-[11px] font-mono rounded-sm transition ${
                            sweepMode === 'pr_curve'
                              ? 'bg-cyan text-canvas font-semibold'
                              : 'text-text-secondary hover:text-text-primary'
                          }`}
                        >
                          PR Curve
                        </button>
                      </div>
                    }
                  >
                    <div className="h-72 w-full">
                      {sweepMode === 'threshold' ? (
                        <ResponsiveContainer width="100%" height="100%">
                          <LineChart
                            data={combinedSweepData}
                            margin={{ top: 10, right: 20, left: -10, bottom: 5 }}
                          >
                            <CartesianGrid strokeDasharray="2 2" stroke="#243C52" />
                            <XAxis
                              dataKey="threshold"
                              stroke="#8FA3B8"
                              fontSize={10}
                              fontFamily="monospace"
                            />
                            <YAxis
                              domain={[65, 100]}
                              stroke="#8FA3B8"
                              fontSize={10}
                              fontFamily="monospace"
                            />
                            <Tooltip contentStyle={CHART_TOOLTIP_STYLE} />
                            <Legend wrapperStyle={{ fontSize: '11px', fontFamily: 'monospace' }} />
                            <Line
                              type="monotone"
                              dataKey="lgb_precision"
                              name="LGBM App Precision %"
                              stroke="#00BFA5"
                              strokeWidth={2}
                              dot={false}
                            />
                            <Line
                              type="monotone"
                              dataKey="lgb_recall"
                              name="LGBM App Recall %"
                              stroke="#F0A44B"
                              strokeWidth={2}
                              dot={false}
                            />
                            <Line
                              type="monotone"
                              dataKey="cat_precision"
                              name="CatBoost Comb Precision %"
                              stroke="#22B8CF"
                              strokeWidth={2}
                              dot={false}
                            />
                            <Line
                              type="monotone"
                              dataKey="cat_recall"
                              name="CatBoost Comb Recall %"
                              stroke="#EF5350"
                              strokeWidth={2}
                              dot={false}
                              strokeDasharray="4 4"
                            />
                          </LineChart>
                        </ResponsiveContainer>
                      ) : (
                        <ResponsiveContainer width="100%" height="100%">
                          <LineChart
                            data={prCurveComparisonData}
                            margin={{ top: 10, right: 20, left: -10, bottom: 5 }}
                          >
                            <CartesianGrid strokeDasharray="2 2" stroke="#243C52" />
                            <XAxis
                              dataKey="recall"
                              name="Recall %"
                              stroke="#8FA3B8"
                              fontSize={10}
                              fontFamily="monospace"
                              unit="%"
                            />
                            <YAxis
                              domain={[70, 100]}
                              stroke="#8FA3B8"
                              fontSize={10}
                              fontFamily="monospace"
                              unit="%"
                            />
                            <Tooltip contentStyle={CHART_TOOLTIP_STYLE} />
                            <Legend wrapperStyle={{ fontSize: '11px', fontFamily: 'monospace' }} />
                            <Line
                              type="monotone"
                              dataKey="lgb_precision"
                              name="LightGBM App Precision %"
                              stroke="#00BFA5"
                              strokeWidth={2.5}
                              dot={{ r: 2 }}
                            />
                            <Line
                              type="monotone"
                              dataKey="cat_precision"
                              name="CatBoost Combined Precision %"
                              stroke="#22B8CF"
                              strokeWidth={2.5}
                              dot={{ r: 2 }}
                            />
                          </LineChart>
                        </ResponsiveContainer>
                      )}
                    </div>
                    <p className="text-[11px] text-text-secondary mt-3 leading-relaxed">
                      Operating thresholds are calibrated for financial cost minimization: LightGBM App blocks/flags above{' '}
                      <span className="font-mono text-amber">t* = 0.1600</span>, while CatBoost Combined uses{' '}
                      <span className="font-mono text-amber">t* = 0.9500</span> for high-precision network-enriched scoring.
                    </p>
                  </SectionCard>
                </div>
              </div>

              {/* Stage 8 PR-AUC & ROC-AUC + Calibration Comparison */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
                <SectionCard
                  title="PR-AUC & ROC-AUC Benchmark"
                  description="All 6 Frozen Stage 8 Checkpoints (N = 34,000)"
                  eyebrow="Ranking Discrimination"
                >
                  <div className="h-64 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={aucBarData} margin={{ top: 10, right: 16, left: -8, bottom: 5 }}>
                        <CartesianGrid strokeDasharray="2 2" stroke="#243C52" vertical={false} />
                        <XAxis
                          dataKey="name"
                          stroke="#8FA3B8"
                          fontSize={10}
                          fontFamily="monospace"
                        />
                        <YAxis
                          domain={[99, 100]}
                          stroke="#8FA3B8"
                          fontSize={10}
                          fontFamily="monospace"
                        />
                        <Tooltip contentStyle={CHART_TOOLTIP_STYLE} />
                        <Legend wrapperStyle={{ fontSize: '11px', fontFamily: 'monospace' }} />
                        <Bar dataKey="pr_auc" name="PR-AUC (%)" fill="#00BFA5" radius={[2, 2, 0, 0]} />
                        <Bar dataKey="roc_auc" name="ROC-AUC (%)" fill="#22B8CF" radius={[2, 2, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </SectionCard>

                <SectionCard
                  title="Probability Calibration Error (Brier & ECE)"
                  description="Platt Sigmoid Calibration Fit (Lower Indicates Better Probability Reliability)"
                  eyebrow="Probability Reliability"
                >
                  <div className="h-64 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={calibrationBarData}
                        margin={{ top: 10, right: 16, left: -4, bottom: 5 }}
                      >
                        <CartesianGrid strokeDasharray="2 2" stroke="#243C52" vertical={false} />
                        <XAxis
                          dataKey="name"
                          stroke="#8FA3B8"
                          fontSize={10}
                          fontFamily="monospace"
                        />
                        <YAxis stroke="#8FA3B8" fontSize={10} fontFamily="monospace" />
                        <Tooltip contentStyle={CHART_TOOLTIP_STYLE} />
                        <Legend wrapperStyle={{ fontSize: '11px', fontFamily: 'monospace' }} />
                        <Bar
                          dataKey="brier_score"
                          name="Brier Score"
                          fill="#00BFA5"
                          radius={[2, 2, 0, 0]}
                        />
                        <Bar
                          dataKey="ece"
                          name="Expected Calibration Error (ECE)"
                          fill="#F0A44B"
                          radius={[2, 2, 0, 0]}
                        />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </SectionCard>
              </div>

              {/* Calibration Metrics Table */}
              <SectionCard
                title="Calibration & Financial Cost Summary (Stage 8)"
                description="Platt scaling maps raw decision margins to calibrated fraud probabilities used at serving time"
                eyebrow="Stage 8 Telemetry Table"
                noPadding
              >
                <DataTable
                  columns={calibrationColumns}
                  data={STAGE8_EVALUATION_METRICS}
                  keyExtractor={(m) => m.model_id}
                  onRowClick={(m) => setSelectedModelId(m.model_id)}
                />
              </SectionCard>

              {/* Active FastAPI Model Registry */}
              <SectionCard
                title={`FastAPI Model Artifact Registry (${registryRows.length} Checkpoints)`}
                description="Live checkpoint metadata from /api/v1/models joined with /api/v1/health load status — click any row to inspect its confusion matrix"
                eyebrow="Runtime Registry"
                noPadding
              >
                <DataTable
                  columns={registryColumns}
                  data={registryRows}
                  keyExtractor={(m) => m.model_id}
                  onRowClick={(m) => setSelectedModelId(m.model_id)}
                  emptyTitle="Registry Unavailable"
                  emptyMessage="No model checkpoints were returned by the inference API."
                />
              </SectionCard>
            </div>
          )}

          {/* ============================================================== */}
          {/* TAB 2: ISOLATED SUPERVISED LAB EXPERIMENTS                     */}
          {/* ============================================================== */}
          {activeTab === 'lab_experiments' && (
            <div className="space-y-6">
              <div className="rounded-sm border border-cyan/35 bg-cyan/10 p-4 text-xs flex items-start gap-3">
                <FlaskConical className="w-5 h-5 text-cyan shrink-0 mt-0.5" />
                <div className="space-y-1">
                  <h4 className="font-mono text-[11px] font-semibold text-cyan uppercase tracking-wider">
                    Data Context: Experimental Sandbox Runs (Isolated From Production Registry)
                  </h4>
                  <p className="text-text-secondary leading-relaxed">
                    Results here come strictly from your saved{' '}
                    <strong className="text-text-primary">Supervised Learning Lab</strong> runs
                    trained on user-selected datasets (e.g., Custom 80K/20K or uploaded CSV sessions).
                    Each run records exact backend ROC/PR curves, confusion matrices, and feature importances without altering production Stage 4–14 models.
                  </p>
                </div>
              </div>

              {labRuns.length === 0 ? (
                <SectionCard
                  title="Saved Supervised Lab Experiments"
                  description="No saved runs found in this user scope"
                  eyebrow="Sandbox History"
                >
                  <EmptyState
                    title="No Experimental Runs Yet"
                    message="Train a supervised fraud detection experiment on a custom or uploaded dataset to inspect its ROC curves, PR curves, confusion matrices, and feature importances here."
                    actionText="Open Supervised Lab"
                    onAction={() => navigate('/supervised')}
                  />
                </SectionCard>
              ) : (
                <>
                  <SectionCard
                    title="Select Completed Experiment Run"
                    description="Scoped to your user account (Admin views workspace runs)"
                    eyebrow="Sandbox Run Inspector"
                    actions={
                      <div className="flex flex-wrap items-center gap-2">
                        <select
                          value={selectedLabRunId}
                          onChange={(e) => setSelectedLabRunId(e.target.value)}
                          aria-label="Select experimental supervised run"
                          className="bg-surface-elevated border border-border rounded-sm px-3 py-1.5 text-xs font-mono text-text-primary focus:outline-none focus:border-cyan"
                        >
                          {labRuns.map((run) => (
                            <option key={run.run_id} value={run.run_id}>
                              {run.dataset_name} · {run.best_model_name} (PR-AUC{' '}
                              {run.best_pr_auc.toFixed(4)})
                            </option>
                          ))}
                        </select>
                        <Button
                          variant="outline"
                          size="sm"
                          onClick={() => navigate('/supervised')}
                        >
                          New Experiment
                        </Button>
                      </div>
                    }
                  >
                    {loadingLabRun ? (
                      <SkeletonCard />
                    ) : !labRunDetail ? (
                      <EmptyState
                        title="Run Details Unavailable"
                        message="Could not retrieve detailed metrics for the selected experimental run."
                      />
                    ) : (
                      <div className="space-y-6">
                        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
                          <StatCard
                            title="Best Experiment Model"
                            value={labRunDetail.best_model_name}
                            subtitle={`Dataset: ${labRunDetail.dataset_name}`}
                            icon={Award}
                            accentColor="teal"
                          />
                          <StatCard
                            title="Split & Target"
                            value={labRunDetail.target_column}
                            subtitle={`${labRunDetail.split_strategy} · Train ${labRunDetail.train_rows.toLocaleString()} / Test ${labRunDetail.test_rows.toLocaleString()}`}
                            icon={Layers}
                            accentColor="cyan"
                          />
                          <StatCard
                            title="Decision Threshold"
                            value={labRunDetail.decision_threshold.toFixed(2)}
                            subtitle={`Scaler: ${labRunDetail.scaler_type} · ${labRunDetail.imbalance_strategy}`}
                            icon={Sliders}
                            accentColor="amber"
                          />
                          <StatCard
                            title="Selected Features"
                            value={labRunDetail.selected_raw_features.length}
                            subtitle={`${labRunDetail.quarantined_columns.length} leakage columns quarantined`}
                            icon={ShieldCheck}
                            accentColor="teal"
                          />
                        </div>

                        {/* Model Selector Pills within Run */}
                        <div className="flex flex-wrap items-center gap-2">
                          {labRunDetail.models.map((m) => (
                            <button
                              key={m.model_id}
                              type="button"
                              onClick={() => setSelectedLabModelId(m.model_id)}
                              className={`px-3 py-1.5 rounded-sm border text-xs font-mono transition ${
                                selectedLabModel?.model_id === m.model_id
                                  ? 'bg-cyan/15 border-cyan text-cyan font-semibold'
                                  : 'bg-surface-elevated border-border text-text-secondary hover:text-text-primary'
                              }`}
                            >
                              {m.display_name} (PR-AUC {m.metrics.pr_auc.toFixed(4)})
                            </button>
                          ))}
                        </div>

                        {selectedLabModel && (
                          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
                            {/* Confusion Matrix for Lab Model */}
                            <div className="lg:col-span-5 bg-surface-elevated/40 border border-border rounded-sm p-4 space-y-4">
                              <div className="flex items-center justify-between border-b border-border pb-2.5">
                                <div>
                                  <h4 className="text-sm font-semibold text-text-primary">
                                    {selectedLabModel.display_name} — Test Holdout
                                  </h4>
                                  <p className="text-[11px] font-mono text-text-secondary">
                                    PR-AUC {selectedLabModel.metrics.pr_auc.toFixed(4)} · ROC-AUC{' '}
                                    {selectedLabModel.metrics.roc_auc.toFixed(4)}
                                  </p>
                                </div>
                                <Badge variant="UNDER_REVIEW" label="Experimental" />
                              </div>

                              <div className="grid grid-cols-2 gap-3 text-center font-mono">
                                <div className="p-3 rounded-sm bg-teal/10 border border-teal/30">
                                  <span className="text-[10px] text-teal uppercase block">TN</span>
                                  <span className="text-xl font-bold text-text-primary">
                                    {selectedLabModel.confusion_matrix.tn.toLocaleString()}
                                  </span>
                                </div>
                                <div className="p-3 rounded-sm bg-fraud/10 border border-fraud/30">
                                  <span className="text-[10px] text-fraud uppercase block">FP</span>
                                  <span className="text-xl font-bold text-fraud">
                                    {selectedLabModel.confusion_matrix.fp.toLocaleString()}
                                  </span>
                                </div>
                                <div className="p-3 rounded-sm bg-amber/10 border border-amber/30">
                                  <span className="text-[10px] text-amber uppercase block">FN</span>
                                  <span className="text-xl font-bold text-amber">
                                    {selectedLabModel.confusion_matrix.fn.toLocaleString()}
                                  </span>
                                </div>
                                <div className="p-3 rounded-sm bg-cyan/10 border border-cyan/30">
                                  <span className="text-[10px] text-cyan uppercase block">TP</span>
                                  <span className="text-xl font-bold text-cyan">
                                    {selectedLabModel.confusion_matrix.tp.toLocaleString()}
                                  </span>
                                </div>
                              </div>

                              <p className="text-xs text-text-secondary leading-relaxed">
                                {selectedLabModel.plain_english_summary}
                              </p>
                            </div>

                            {/* Real PR & ROC Curve Comparison for Lab Model */}
                            <div className="lg:col-span-7 bg-surface-elevated/40 border border-border rounded-sm p-4 space-y-4">
                              <div className="border-b border-border pb-2.5 flex flex-wrap items-center justify-between gap-2">
                                <h4 className="text-sm font-semibold text-text-primary">
                                  Measured Test PR &amp; ROC Curves ({selectedLabModel.display_name})
                                </h4>
                                <span className="font-mono text-[11px] text-text-secondary">
                                  Precision {(selectedLabModel.metrics.precision * 100).toFixed(1)}% ·
                                  Recall {(selectedLabModel.metrics.recall * 100).toFixed(1)}% · F1{' '}
                                  {(selectedLabModel.metrics.f1_score * 100).toFixed(1)}%
                                </span>
                              </div>
                              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                                <div className="h-52">
                                  <p className="text-[10px] font-mono uppercase text-teal mb-1">
                                    Precision-Recall Curve
                                  </p>
                                  <ResponsiveContainer width="100%" height="100%">
                                    <LineChart data={selectedLabModel.pr_curve}>
                                      <CartesianGrid strokeDasharray="2 2" stroke="#243C52" />
                                      <XAxis
                                        dataKey="x"
                                        stroke="#8FA3B8"
                                        fontSize={10}
                                        fontFamily="monospace"
                                        type="number"
                                        domain={[0, 1]}
                                      />
                                      <YAxis
                                        domain={[0, 1]}
                                        stroke="#8FA3B8"
                                        fontSize={10}
                                        fontFamily="monospace"
                                      />
                                      <Tooltip contentStyle={CHART_TOOLTIP_STYLE} />
                                      <Line
                                        type="monotone"
                                        dataKey="y"
                                        name="Precision"
                                        stroke={
                                          MODEL_COLORS[selectedLabModel.model_id] || '#00BFA5'
                                        }
                                        strokeWidth={2}
                                        dot={false}
                                      />
                                    </LineChart>
                                  </ResponsiveContainer>
                                </div>
                                <div className="h-52">
                                  <p className="text-[10px] font-mono uppercase text-cyan mb-1">
                                    ROC Curve (FPR vs TPR)
                                  </p>
                                  <ResponsiveContainer width="100%" height="100%">
                                    <LineChart data={selectedLabModel.roc_curve}>
                                      <CartesianGrid strokeDasharray="2 2" stroke="#243C52" />
                                      <XAxis
                                        dataKey="x"
                                        stroke="#8FA3B8"
                                        fontSize={10}
                                        fontFamily="monospace"
                                        type="number"
                                        domain={[0, 1]}
                                      />
                                      <YAxis
                                        domain={[0, 1]}
                                        stroke="#8FA3B8"
                                        fontSize={10}
                                        fontFamily="monospace"
                                      />
                                      <Tooltip contentStyle={CHART_TOOLTIP_STYLE} />
                                      <Line
                                        type="monotone"
                                        dataKey="y"
                                        name="True Positive Rate"
                                        stroke="#22B8CF"
                                        strokeWidth={2}
                                        dot={false}
                                      />
                                    </LineChart>
                                  </ResponsiveContainer>
                                </div>
                              </div>
                            </div>
                          </div>
                        )}
                      </div>
                    )}
                  </SectionCard>
                </>
              )}
            </div>
          )}

          {/* ============================================================== */}
          {/* TAB 3: LIVE POSTGRESQL OPERATIONAL TELEMETRY                   */}
          {/* ============================================================== */}
          {activeTab === 'live_telemetry' && (
            <div className="space-y-6">
              <div className="rounded-sm border border-amber/35 bg-amber/10 p-4 text-xs flex items-start gap-3">
                <Database className="w-5 h-5 text-amber shrink-0 mt-0.5" />
                <div className="space-y-1">
                  <h4 className="font-mono text-[11px] font-semibold text-amber uppercase tracking-wider">
                    Data Context: Workspace Operational Database (Live Demo Traffic Only)
                  </h4>
                  <p className="text-text-secondary leading-relaxed">
                    {liveSummary?.disclaimer ||
                      'Live operational figures reflect transactions scored in your PostgreSQL workspace scope. Ground-truth fraud labels are generally unavailable in operational inference logs, so these counts must not be interpreted as offline model accuracy.'}
                  </p>
                </div>
              </div>

              {!liveSummary ? (
                <SectionCard
                  title="Operational Prediction Telemetry"
                  description="PostgreSQL operational metrics"
                  eyebrow="Workspace Database"
                >
                  <EmptyState
                    title="Telemetry Unavailable"
                    message="Could not retrieve operational database summary."
                  />
                </SectionCard>
              ) : (
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
                  <StatCard
                    title="Transactions Analyzed"
                    value={liveSummary.total_transactions_analyzed.toLocaleString()}
                    subtitle={`${liveSummary.total_predictions.toLocaleString()} prediction runs recorded`}
                    icon={Database}
                    accentColor="cyan"
                  />
                  <StatCard
                    title="Flagged Fraud Rate"
                    value={`${livePredictionRatePct}%`}
                    subtitle={`${liveSummary.predicted_fraud_count.toLocaleString()} flagged / ${liveSummary.predicted_genuine_count.toLocaleString()} cleared`}
                    icon={Activity}
                    accentColor="amber"
                  />
                  <StatCard
                    title="High-Risk Escalations"
                    value={liveSummary.high_risk_transactions.toLocaleString()}
                    subtitle="Transactions reaching HIGH or CRITICAL tier"
                    icon={ShieldCheck}
                    accentColor="red"
                  />
                  <StatCard
                    title="Alert Queue Balance"
                    value={`${liveSummary.open_alerts} Open`}
                    subtitle={`${liveSummary.resolved_alerts} alerts resolved in workspace`}
                    icon={Layers}
                    accentColor="teal"
                  />
                </div>
              )}
            </div>
          )}

          {/* ============================================================== */}
          {/* PLAIN-LANGUAGE ML METRICS GUIDE (ALWAYS VISIBLE)               */}
          {/* ============================================================== */}
          <SectionCard
            title="Plain-Language Guide to Fraud Evaluation Metrics"
            description="Designed for analysts, risk officers, and academic reviewers without requiring ML mathematics background"
            eyebrow="Metric Reference"
          >
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4 text-xs">
              <div className="p-3.5 rounded-sm bg-surface-elevated/60 border border-border space-y-1.5">
                <h4 className="font-mono text-[11px] font-semibold text-teal uppercase">
                  PR-AUC (Precision-Recall Area)
                </h4>
                <p className="text-text-secondary leading-relaxed">
                  The primary fraud benchmark when fraudulent payments are rare (2%). Measures how cleanly the model catches fraud without flooding investigators with false alarms.
                </p>
              </div>
              <div className="p-3.5 rounded-sm bg-surface-elevated/60 border border-border space-y-1.5">
                <h4 className="font-mono text-[11px] font-semibold text-cyan uppercase">
                  ROC-AUC (Ranking Separation)
                </h4>
                <p className="text-text-secondary leading-relaxed">
                  Measures the probability that a randomly picked fraudulent payment receives a higher risk score than a randomly picked legitimate payment.
                </p>
              </div>
              <div className="p-3.5 rounded-sm bg-surface-elevated/60 border border-border space-y-1.5">
                <h4 className="font-mono text-[11px] font-semibold text-amber uppercase">
                  Precision vs. Recall
                </h4>
                <p className="text-text-secondary leading-relaxed">
                  <strong className="text-text-primary">Precision</strong> = how often an alert is actually fraud.{' '}
                  <strong className="text-text-primary">Recall</strong> = what fraction of real fraud cases were caught instead of missed.
                </p>
              </div>
              <div className="p-3.5 rounded-sm bg-surface-elevated/60 border border-border space-y-1.5">
                <h4 className="font-mono text-[11px] font-semibold text-text-primary uppercase">
                  F1-Score
                </h4>
                <p className="text-text-secondary leading-relaxed">
                  Single balanced score combining Precision and Recall so high recall does not hide an unmanageable flood of false alerts.
                </p>
              </div>
              <div className="p-3.5 rounded-sm bg-surface-elevated/60 border border-border space-y-1.5">
                <h4 className="font-mono text-[11px] font-semibold text-teal uppercase">
                  Calibration (Brier &amp; ECE)
                </h4>
                <p className="text-text-secondary leading-relaxed">
                  Verifies that a predicted <span className="font-mono">80%</span> risk score actually corresponds to roughly 80 frauds per 100 similar payments. Lower Brier/ECE means more trustworthy probabilities.
                </p>
              </div>
              <div className="p-3.5 rounded-sm bg-surface-elevated/60 border border-border space-y-1.5">
                <h4 className="font-mono text-[11px] font-semibold text-cyan uppercase">
                  Operating Threshold (t*)
                </h4>
                <p className="text-text-secondary leading-relaxed">
                  The probability cutoff where a payment switches from Cleared to Flagged. Calibrated per model (<span className="font-mono">0.16</span> vs <span className="font-mono">0.95</span>) to minimize net fraud + review cost.
                </p>
              </div>
            </div>
          </SectionCard>
        </>
      )}
    </div>
  );
};
