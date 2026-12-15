/**
 * services/supervisedService.ts — Supervised Learning Lab API Client (Step 3)
 * ============================================================================
 */

import { apiClient } from './api';
import {
  SupervisedCatalogResponse,
  SupervisedDatasetInspectResponse,
  SupervisedRunListResponse,
  SupervisedRunStatusResponse,
  SupervisedTrainRequest,
} from '../types/api';

export const supervisedService = {
  async getCatalog(): Promise<SupervisedCatalogResponse> {
    const response = await apiClient.get<SupervisedCatalogResponse>('/supervised/datasets');
    return response.data;
  },

  async inspectDataset(
    datasetRef: string,
    targetColumn?: string
  ): Promise<SupervisedDatasetInspectResponse> {
    const response = await apiClient.get<SupervisedDatasetInspectResponse>(
      '/supervised/datasets/inspect',
      {
        params: {
          dataset_ref: datasetRef,
          ...(targetColumn ? { target_column: targetColumn } : {}),
        },
        timeout: 60000,
      }
    );
    return response.data;
  },

  async startTraining(request: SupervisedTrainRequest): Promise<SupervisedRunStatusResponse> {
    const response = await apiClient.post<SupervisedRunStatusResponse>(
      '/supervised/train',
      request,
      { timeout: 60000 }
    );
    return response.data;
  },

  async getRunStatus(runId: string): Promise<SupervisedRunStatusResponse> {
    const response = await apiClient.get<SupervisedRunStatusResponse>(
      `/supervised/runs/${encodeURIComponent(runId)}`
    );
    return response.data;
  },

  async listRuns(): Promise<SupervisedRunListResponse> {
    const response = await apiClient.get<SupervisedRunListResponse>('/supervised/runs');
    return response.data;
  },
};
