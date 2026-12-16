/**
 * services/predictionService.ts — Inference and Explainability Services
 * ====================================================================
 */

import { apiClient } from './api';
import {
  SinglePredictionRequest,
  SinglePredictionResponse,
  BatchPredictionRequest,
  BatchPredictionResponse,
  BatchComparisonResponse,
  CsvInspectionResponse,
  ExplanationRequest,
  ExplanationResponse,
} from '../types/api';

export const predictionService = {
  async predictSingle(data: SinglePredictionRequest): Promise<SinglePredictionResponse> {
    const response = await apiClient.post<SinglePredictionResponse>('/predict', data);
    return response.data;
  },

  async predictBatch(data: BatchPredictionRequest): Promise<BatchPredictionResponse> {
    const response = await apiClient.post<BatchPredictionResponse>('/predict/batch', data);
    return response.data;
  },

  async inspectBatchCsv(file: File, modelId: string): Promise<CsvInspectionResponse> {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('model_id', modelId);
    const response = await apiClient.post<CsvInspectionResponse>('/predict/batch/inspect', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
    });
    return response.data;
  },

  async uploadBatchCsv(
    file: File,
    modelId: string,
    workspaceId: 'private' | 'shared_demo' = 'private'
  ): Promise<BatchPredictionResponse> {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('model_id', modelId);
    formData.append('workspace_id', workspaceId);
    formData.append('visibility', workspaceId === 'shared_demo' ? 'SHARED_DEMO' : 'PRIVATE');
    const response = await apiClient.post<BatchPredictionResponse>('/predict/batch/upload', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
    });
    return response.data;
  },

  async compareBatchCsv(
    file: File,
    primaryModelId = 'optimized_lightgbm_app',
    secondaryModelId = 'optimized_catboost_combined',
    workspaceId: 'private' | 'shared_demo' = 'private'
  ): Promise<BatchComparisonResponse> {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('primary_model_id', primaryModelId);
    formData.append('secondary_model_id', secondaryModelId);
    formData.append('workspace_id', workspaceId);
    formData.append('visibility', workspaceId === 'shared_demo' ? 'SHARED_DEMO' : 'PRIVATE');
    const response = await apiClient.post<BatchComparisonResponse>('/predict/batch/compare', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
    });
    return response.data;
  },

  async getExplanation(data: ExplanationRequest): Promise<ExplanationResponse> {
    const response = await apiClient.post<ExplanationResponse>('/explain', data);
    return response.data;
  },
};
