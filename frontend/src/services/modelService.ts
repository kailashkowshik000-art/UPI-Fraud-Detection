/**
 * services/modelService.ts — Model Registry Catalog Services
 * ==========================================================
 */

import { apiClient } from './api';
import {
  ModelListResponse,
  ModelInfoItem,
} from '../types/api';

export const modelService = {
  async listModels(): Promise<ModelListResponse> {
    const response = await apiClient.get<ModelListResponse>('/models');
    return response.data;
  },

  async getModelDetail(modelId: string): Promise<ModelInfoItem> {
    const response = await apiClient.get<ModelInfoItem>(`/models/${modelId}`);
    return response.data;
  },
};
