/**
 * services/datasetService.ts — Dataset Cleaning, Preview & Download API Client
 * ==============================================================================
 */

import { apiClient } from './api';
import {
  DatasetPreviewResponse,
  DatasetSessionListResponse,
  DatasetUploadResponse,
} from '../types/api';

export const datasetService = {
  async listSessions(): Promise<DatasetSessionListResponse> {
    const response = await apiClient.get<DatasetSessionListResponse>('/datasets');
    return response.data;
  },

  async uploadDataset(file: File): Promise<DatasetUploadResponse> {
    const formData = new FormData();
    formData.append('file', file);
    const response = await apiClient.post<DatasetUploadResponse>('/datasets/upload', formData, {
      headers: {
        'Content-Type': undefined as unknown as string,
      },
      timeout: 120000,
    });
    return response.data;
  },

  async getSummary(sessionId: string): Promise<DatasetUploadResponse> {
    const response = await apiClient.get<DatasetUploadResponse>(`/datasets/${encodeURIComponent(sessionId)}`);
    return response.data;
  },

  async getPreview(
    sessionId: string,
    page: number = 1,
    pageSize: number = 25,
    filterMode: 'all' | 'modified_only' | 'flagged_only' = 'all'
  ): Promise<DatasetPreviewResponse> {
    const response = await apiClient.get<DatasetPreviewResponse>(
      `/datasets/${encodeURIComponent(sessionId)}/preview`,
      {
        params: { page, page_size: pageSize, filter_mode: filterMode },
      }
    );
    return response.data;
  },

  getDownloadUrl(sessionId: string): string {
    const baseUrl = apiClient.defaults.baseURL || 'http://localhost:8000/api/v1';
    return `${baseUrl}/datasets/${encodeURIComponent(sessionId)}/download`;
  },

  async downloadCleanedCsv(sessionId: string, suggestedFilename: string): Promise<void> {
    const response = await apiClient.get(`/datasets/${encodeURIComponent(sessionId)}/download`, {
      responseType: 'blob',
    });
    const blob = new Blob([response.data], { type: 'text/csv;charset=utf-8;' });
    const url = window.URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.setAttribute('download', suggestedFilename);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    window.URL.revokeObjectURL(url);
  },
};
