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

  async getExplanation(data: ExplanationRequest): Promise<ExplanationResponse> {
    const response = await apiClient.post<ExplanationResponse>('/explain', data);
    return response.data;
  },
};
