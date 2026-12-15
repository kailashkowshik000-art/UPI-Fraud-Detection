/**
 * services/predictionHistoryService.ts — Historical Prediction Query Service
 * ==========================================================================
 * Retrieves persisted PostgreSQL model predictions with optional filtering
 * by date range, risk level, model name, or predicted class.
 */

import { apiClient } from './api';
import { PredictionListResponse, PredictionResponseItem } from '../types/api';

export interface PredictionQueryParams {
  limit?: number;
  offset?: number;
  model_name?: string;
  predicted_class?: number;
  risk_level?: string;
  start_date?: string;
  end_date?: string;
}

export const predictionHistoryService = {
  async listPredictions(params?: PredictionQueryParams): Promise<PredictionListResponse> {
    const response = await apiClient.get<PredictionListResponse>('/predictions', { params });
    return response.data;
  },

  /**
   * Paginates /predictions safely (respecting backend max limit=100 per call)
   * up to maxRecords so graph joins never lose older predictions due to duplicate rows.
   */
  async listRecentPredictionsPaged(
    maxRecords = 500,
    params?: Omit<PredictionQueryParams, 'limit' | 'offset'>
  ): Promise<PredictionListResponse> {
    const pageSize = 100;
    const first = await this.listPredictions({ ...params, limit: pageSize, offset: 0 });
    const collected = [...first.predictions];
    let offset = pageSize;

    while (collected.length < Math.min(first.total, maxRecords)) {
      const next = await this.listPredictions({ ...params, limit: pageSize, offset });
      if (next.predictions.length === 0) break;
      collected.push(...next.predictions);
      offset += pageSize;
    }

    return {
      total: first.total,
      limit: collected.length,
      offset: 0,
      predictions: collected,
    };
  },

  async getPredictionDetail(predictionId: number): Promise<PredictionResponseItem> {
    const response = await apiClient.get<PredictionResponseItem>(`/predictions/${predictionId}`);
    return response.data;
  },
};
