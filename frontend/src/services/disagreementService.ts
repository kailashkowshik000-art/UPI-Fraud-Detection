/**
 * services/disagreementService.ts — Model Disagreement Investigation API Client
 * ============================================================================
 */

import { apiClient } from './api';
import type {
  DisagreementDetailResponse,
  DisagreementExplainabilityResponse,
  DisagreementHistoryItem,
  DisagreementListResponse,
  DisagreementSummaryResponse,
} from '../types/api';

export interface DisagreementListParams {
  batch_id?: string;
  disagreement_category?: string;
  priority?: string;
  review_status?: string;
  search?: string;
  include_shared_demo?: boolean;
  limit?: number;
  offset?: number;
}

export const disagreementService = {
  async list(params: DisagreementListParams = {}): Promise<DisagreementListResponse> {
    const response = await apiClient.get<DisagreementListResponse>('/disagreements', { params });
    return response.data;
  },

  async getSummary(batchId?: string): Promise<DisagreementSummaryResponse> {
    const response = await apiClient.get<DisagreementSummaryResponse>('/disagreements/summary', {
      params: batchId ? { batch_id: batchId } : {},
    });
    return response.data;
  },

  async getDetail(investigationId: string): Promise<DisagreementDetailResponse> {
    const response = await apiClient.get<DisagreementDetailResponse>(
      `/disagreements/${encodeURIComponent(investigationId)}`
    );
    return response.data;
  },

  async getExplainability(investigationId: string, topN = 5): Promise<DisagreementExplainabilityResponse> {
    const response = await apiClient.get<DisagreementExplainabilityResponse>(
      `/disagreements/${encodeURIComponent(investigationId)}/explain`,
      { params: { top_n: topN } }
    );
    return response.data;
  },

  async updateInvestigation(
    investigationId: string,
    payload: {
      review_status?: string;
      investigation_priority?: string;
      analyst_notes?: string;
    }
  ): Promise<DisagreementDetailResponse> {
    const response = await apiClient.patch<DisagreementDetailResponse>(
      `/disagreements/${encodeURIComponent(investigationId)}`,
      payload
    );
    return response.data;
  },

  async addNote(investigationId: string, note: string): Promise<DisagreementDetailResponse> {
    const response = await apiClient.post<DisagreementDetailResponse>(
      `/disagreements/${encodeURIComponent(investigationId)}/notes`,
      { note }
    );
    return response.data;
  },

  async getHistory(investigationId: string): Promise<DisagreementHistoryItem[]> {
    const response = await apiClient.get<DisagreementHistoryItem[]>(
      `/disagreements/${encodeURIComponent(investigationId)}/history`
    );
    return response.data;
  },
};
