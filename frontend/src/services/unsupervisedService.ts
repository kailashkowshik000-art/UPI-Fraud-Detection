/**
 * services/unsupervisedService.ts — Unsupervised Learning Lab API Client (Step 4)
 * ================================================================================
 */

import { apiClient } from './api';
import {
  UnsupervisedAnalyzeRequest,
  UnsupervisedCatalogResponse,
  UnsupervisedDatasetInspectResponse,
  UnsupervisedRunListResponse,
  UnsupervisedRunStatusResponse,
} from '../types/api';

export const unsupervisedService = {
  async getCatalog(): Promise<UnsupervisedCatalogResponse> {
    const response = await apiClient.get<UnsupervisedCatalogResponse>('/unsupervised/datasets');
    return response.data;
  },

  async inspectDataset(datasetRef: string): Promise<UnsupervisedDatasetInspectResponse> {
    const response = await apiClient.get<UnsupervisedDatasetInspectResponse>(
      '/unsupervised/datasets/inspect',
      { params: { dataset_ref: datasetRef }, timeout: 60000 }
    );
    return response.data;
  },

  async startAnalysis(request: UnsupervisedAnalyzeRequest): Promise<UnsupervisedRunStatusResponse> {
    const response = await apiClient.post<UnsupervisedRunStatusResponse>(
      '/unsupervised/analyze',
      request,
      { timeout: 60000 }
    );
    return response.data;
  },

  async getRunStatus(runId: string): Promise<UnsupervisedRunStatusResponse> {
    const response = await apiClient.get<UnsupervisedRunStatusResponse>(
      `/unsupervised/runs/${encodeURIComponent(runId)}`
    );
    return response.data;
  },

  async listRuns(): Promise<UnsupervisedRunListResponse> {
    const response = await apiClient.get<UnsupervisedRunListResponse>('/unsupervised/runs');
    return response.data;
  },

  async exportCsv(runId: string): Promise<void> {
    const response = await apiClient.get(
      `/unsupervised/runs/${encodeURIComponent(runId)}/export`,
      { responseType: 'blob' }
    );
    const blob = new Blob([response.data], { type: 'text/csv;charset=utf-8;' });
    const url = window.URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.setAttribute('download', `${runId}_anomaly_results.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    window.URL.revokeObjectURL(url);
  },
};
