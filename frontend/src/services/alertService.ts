/**
 * services/alertService.ts — Fraud Alert Services
 * ===============================================
 */

import { apiClient } from './api';
import {
  AlertListResponse,
  AlertResponseItem,
  AlertStatusUpdate,
} from '../types/api';

export interface AlertQueryParams {
  limit?: number;
  offset?: number;
  alert_status?: string;
  alert_level?: string;
}

export const alertService = {
  async listAlerts(params?: AlertQueryParams): Promise<AlertListResponse> {
    const response = await apiClient.get<AlertListResponse>('/alerts', { params });
    return response.data;
  },

  async getAlertDetail(alertId: number): Promise<AlertResponseItem> {
    const response = await apiClient.get<AlertResponseItem>(`/alerts/${alertId}`);
    return response.data;
  },

  async updateAlertStatus(alertId: number, data: AlertStatusUpdate): Promise<AlertResponseItem> {
    const response = await apiClient.patch<AlertResponseItem>(`/alerts/${alertId}`, data);
    return response.data;
  },
};
