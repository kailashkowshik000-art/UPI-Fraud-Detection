/**
 * services/analyticsService.ts — Analytics and System Health Services
 * ==================================================================
 */

import { apiClient } from './api';
import {
  AnalyticsSummaryResponse,
  HealthResponse,
} from '../types/api';

export const analyticsService = {
  async getAnalyticsSummary(): Promise<AnalyticsSummaryResponse> {
    const response = await apiClient.get<AnalyticsSummaryResponse>('/analytics/summary');
    return response.data;
  },

  async getHealth(): Promise<HealthResponse> {
    const response = await apiClient.get<HealthResponse>('/health');
    return response.data;
  },
};
