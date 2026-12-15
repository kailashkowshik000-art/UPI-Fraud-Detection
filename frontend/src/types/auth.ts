export type UserRole = 'admin' | 'analyst' | 'viewer';

export interface UserPublic {
  id: number;
  full_name: string;
  username: string;
  email: string;
  role: UserRole | string;
  is_active: boolean;
  is_verified: boolean;
  require_password_reset?: boolean;
  created_at: string;
  updated_at: string;
  last_login_at?: string | null;
}

export interface AdminUserListResponse {
  total: number;
  items: UserPublic[];
}

export interface DevelopmentPreviewNotice {
  mode: string;
  message: string;
  verification_token?: string | null;
  verification_url?: string | null;
  reset_token?: string | null;
  reset_url?: string | null;
  recovery_token?: string | null;
  recovery_url?: string | null;
}

export interface AuthActionResponse {
  success: boolean;
  message: string;
  user?: UserPublic | null;
  smtp_configured: boolean;
  development_preview?: DevelopmentPreviewNotice | null;
}

export interface ResetTokenValidationResponse {
  valid: boolean;
  message: string;
}

export interface RegisterPayload {
  full_name: string;
  email: string;
  username: string;
  password: string;
  confirm_password: string;
  accept_terms: boolean;
}

export interface LoginPayload {
  identifier: string;
  password: string;
  remember_me: boolean;
}

export interface ResetPasswordPayload {
  token: string;
  new_password: string;
  confirm_new_password: string;
}

export interface ChangePasswordPayload {
  current_password: string;
  new_password: string;
  confirm_new_password: string;
}

export interface RecoveryRequestItem {
  id: number;
  user_id?: number | null;
  submitted_identifier: string;
  contact_email?: string | null;
  request_type: string;
  reason: string;
  status: string;
  reviewed_by_user_id?: number | null;
  decision_notes?: string | null;
  reviewed_at?: string | null;
  created_at: string;
}

export interface RecoveryRequestListResponse {
  total: number;
  items: RecoveryRequestItem[];
}

export interface AuditLogItem {
  id: number;
  user_id?: number | null;
  actor_user_id?: number | null;
  event_type: string;
  outcome: string;
  ip_address?: string | null;
  details_json?: Record<string, unknown> | null;
  created_at: string;
}

export interface AuditLogListResponse {
  total: number;
  items: AuditLogItem[];
}
