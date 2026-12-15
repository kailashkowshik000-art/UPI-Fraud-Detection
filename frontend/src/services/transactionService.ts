/**
 * services/transactionService.ts — Transaction History Services
 * ============================================================
 */

import { apiClient } from './api';
import {
  TransactionListResponse,
  TransactionDetailResponse,
  ExplanationResponse,
} from '../types/api';

export interface TransactionQueryParams {
  limit?: number;
  offset?: number;
  sender_id?: string;
  receiver_id?: string;
  transaction_status?: string;
  min_amount?: number;
  max_amount?: number;
}

export const transactionService = {
  async listTransactions(params?: TransactionQueryParams): Promise<TransactionListResponse> {
    const response = await apiClient.get<TransactionListResponse>('/transactions', { params });
    return response.data;
  },

  async getTransactionDetail(transactionId: string): Promise<TransactionDetailResponse> {
    const response = await apiClient.get<TransactionDetailResponse>(`/transactions/${transactionId}`);
    return response.data;
  },

  async getTransactionExplanation(
    transactionId: string,
    modelId?: string,
    topN: number = 5
  ): Promise<ExplanationResponse> {
    const response = await apiClient.get<ExplanationResponse>(
      `/transactions/${encodeURIComponent(transactionId)}/explain`,
      { params: { ...(modelId ? { model_id: modelId } : {}), top_n: topN } }
    );
    return response.data;
  },
};
