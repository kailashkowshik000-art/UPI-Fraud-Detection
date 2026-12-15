import React from 'react';
import { useNavigate } from 'react-router-dom';
import { Layers } from 'lucide-react';
import { Button } from '../components/common/Button';
import { PageHeader } from '../components/common/PageHeader';
import { TransactionScoringWorkspace } from '../components/predict/TransactionScoringWorkspace';

export const FraudDetection: React.FC = () => {
  const navigate = useNavigate();

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Stage 10 Inference // Predict Transaction"
        title="Transaction Prediction Workspace"
        description="Evaluate individual UPI transaction telemetry using frozen LightGBM (Application-Only, t* = 0.1600) or CatBoost (Combined, t* = 0.9500) with Platt probability calibration, TreeSHAP explanation, and PostgreSQL persistence."
        actions={
          <Button
            variant="secondary"
            size="sm"
            leftIcon={<Layers className="w-3.5 h-3.5 text-cyan" aria-hidden="true" />}
            onClick={() => navigate('/batch')}
          >
            Batch Scoring
          </Button>
        }
      />

      <TransactionScoringWorkspace mode="standalone" defaultPresetKey="benign_qr" />
    </div>
  );
};
