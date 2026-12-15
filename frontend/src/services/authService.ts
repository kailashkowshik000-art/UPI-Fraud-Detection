import { apiClient } from './api';
import {
  AdminUserListResponse,
  AuditLogListResponse,
  AuthActionResponse,
  ChangePasswordPayload,
  LoginPayload,
  RecoveryRequestListResponse,
  RegisterPayload,
  ResetPasswordPayload,
  ResetTokenValidationResponse,
  UserPublic,
  UserRole,
} from '../types/auth';

export const authService = {
  async register(payload: RegisterPayload): Promise<AuthActionResponse> {
    const response = await apiClient.post<AuthActionResponse>('/auth/register', payload);
    return response.data;
  },

  async login(payload: LoginPayload): Promise<AuthActionResponse> {
    const response = await apiClient.post<AuthActionResponse>('/auth/login', payload);
    return response.data;
  },

  async logout(): Promise<AuthActionResponse> {
    const response = await apiClient.post<AuthActionResponse>('/auth/logout');
    return response.data;
  },

  async getMe(): Promise<UserPublic> {
    const response = await apiClient.get<UserPublic>('/auth/me');
    return response.data;
  },

  async forgotPassword(email: string): Promise<AuthActionResponse> {
    const response = await apiClient.post<AuthActionResponse>('/auth/forgot-password', { email });
    return response.data;
  },

  async validateResetToken(token: string): Promise<ResetTokenValidationResponse> {
    const response = await apiClient.get<ResetTokenValidationResponse>('/auth/reset-password/validate', {
      params: { token },
    });
    return response.data;
  },

  async resetPassword(payload: ResetPasswordPayload): Promise<AuthActionResponse> {
    const response = await apiClient.post<AuthActionResponse>('/auth/reset-password', payload);
    return response.data;
  },

  async verifyEmail(token: string): Promise<AuthActionResponse> {
    const response = await apiClient.post<AuthActionResponse>('/auth/verify-email', { token });
    return response.data;
  },

  async resendVerification(email?: string): Promise<AuthActionResponse> {
    const response = await apiClient.post<AuthActionResponse>('/auth/resend-verification', {
      email: email || null,
    });
    return response.data;
  },

  async changePassword(payload: ChangePasswordPayload): Promise<AuthActionResponse> {
    const response = await apiClient.post<AuthActionResponse>('/auth/change-password', payload);
    return response.data;
  },

  async recoverUsername(email: string): Promise<AuthActionResponse> {
    const response = await apiClient.post<AuthActionResponse>('/auth/recover-username', { email });
    return response.data;
  },

  async requestLockedRecovery(email: string): Promise<AuthActionResponse> {
    const response = await apiClient.post<AuthActionResponse>('/auth/recovery/locked/request', { email });
    return response.data;
  },

  async confirmLockedRecovery(token: string): Promise<AuthActionResponse> {
    const response = await apiClient.post<AuthActionResponse>('/auth/recovery/locked/confirm', { token });
    return response.data;
  },

  async requestSuspiciousRecovery(email: string): Promise<AuthActionResponse> {
    const response = await apiClient.post<AuthActionResponse>('/auth/recovery/suspicious/request', { email });
    return response.data;
  },

  async confirmSuspiciousRecovery(
    token: string,
    requirePasswordReset: boolean = true
  ): Promise<AuthActionResponse> {
    const response = await apiClient.post<AuthActionResponse>('/auth/recovery/suspicious/confirm', {
      token,
      require_password_reset: requirePasswordReset,
    });
    return response.data;
  },

  async revokeOwnSessions(): Promise<AuthActionResponse> {
    const response = await apiClient.post<AuthActionResponse>('/auth/revoke-sessions');
    return response.data;
  },

  async submitLostEmailRequest(
    username: string,
    contactEmail: string | undefined,
    explanation: string
  ): Promise<AuthActionResponse> {
    const response = await apiClient.post<AuthActionResponse>('/auth/recovery/lost-email', {
      username,
      contact_email: contactEmail || null,
      explanation,
    });
    return response.data;
  },

  async submitReactivationRequest(
    identifier: string,
    contactEmail: string | undefined,
    explanation: string
  ): Promise<AuthActionResponse> {
    const response = await apiClient.post<AuthActionResponse>('/auth/recovery/reactivation', {
      identifier,
      contact_email: contactEmail || null,
      explanation,
    });
    return response.data;
  },

  async listRecoveryRequests(
    statusFilter?: string,
    requestType?: string
  ): Promise<RecoveryRequestListResponse> {
    const response = await apiClient.get<RecoveryRequestListResponse>('/auth/admin/recovery-requests', {
      params: {
        status_filter: statusFilter || undefined,
        request_type: requestType || undefined,
      },
    });
    return response.data;
  },

  async decideRecoveryRequest(
    requestId: number,
    decision: 'APPROVED' | 'REJECTED',
    decisionNotes: string,
    newEmail?: string
  ): Promise<AuthActionResponse> {
    const response = await apiClient.post<AuthActionResponse>(
      `/auth/admin/recovery-requests/${requestId}/decision`,
      {
        decision,
        decision_notes: decisionNotes,
        new_email: newEmail || null,
      }
    );
    return response.data;
  },

  async listAuditLogs(limit: number = 50): Promise<AuditLogListResponse> {
    const response = await apiClient.get<AuditLogListResponse>('/auth/admin/audit-logs', {
      params: { limit },
    });
    return response.data;
  },

  async listMyRecoveryRequests(): Promise<RecoveryRequestListResponse> {
    const response = await apiClient.get<RecoveryRequestListResponse>('/auth/recovery/my-requests');
    return response.data;
  },

  async listUsers(params?: {
    search?: string;
    role?: string;
    status_filter?: string;
    limit?: number;
    offset?: number;
  }): Promise<AdminUserListResponse> {
    const response = await apiClient.get<AdminUserListResponse>('/auth/admin/users', {
      params: {
        search: params?.search?.trim() || undefined,
        role: params?.role || undefined,
        status_filter: params?.status_filter || undefined,
        limit: params?.limit ?? 100,
        offset: params?.offset ?? 0,
      },
    });
    return response.data;
  },

  async updateUserStatus(
    userId: number,
    isActive: boolean,
    reason?: string
  ): Promise<AuthActionResponse> {
    const response = await apiClient.patch<AuthActionResponse>(
      `/auth/admin/users/${userId}/status`,
      {
        is_active: isActive,
        reason: reason || undefined,
      }
    );
    return response.data;
  },

  async updateUserRole(
    userId: number,
    role: UserRole,
    reason?: string
  ): Promise<AuthActionResponse> {
    const response = await apiClient.patch<AuthActionResponse>(
      `/auth/admin/users/${userId}/role`,
      {
        role,
        reason: reason || undefined,
      }
    );
    return response.data;
  },
};
