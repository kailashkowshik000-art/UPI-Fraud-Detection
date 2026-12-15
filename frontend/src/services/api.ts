/**
 * services/api.ts — Centralized Axios HTTP Client
 * ===============================================
 * Configured with same-origin credentialed cookies, CSRF double-submit header
 * propagation, timeout, and unified backend error extraction.
 * Never persists sensitive credentials in localStorage/sessionStorage.
 */

import axios, { AxiosError, InternalAxiosRequestConfig } from 'axios';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '/api/v1';

const MUTATING_METHODS = new Set(['POST', 'PUT', 'PATCH', 'DELETE']);

function readCookieValue(name: string): string | null {
  if (typeof document === 'undefined' || !document.cookie) return null;
  const escaped = name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const match = document.cookie.match(new RegExp(`(?:^|; )${escaped}=([^;]*)`));
  return match ? decodeURIComponent(match[1]) : null;
}

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 45000,
  withCredentials: true,
  headers: {
    'Content-Type': 'application/json',
    Accept: 'application/json',
  },
});

apiClient.interceptors.request.use((config: InternalAxiosRequestConfig) => {
  const method = (config.method || 'GET').toUpperCase();
  if (MUTATING_METHODS.has(method)) {
    const csrfToken = readCookieValue('upi_csrf');
    if (csrfToken) {
      config.headers.set('X-CSRF-Token', csrfToken);
    }
  }
  return config;
});

apiClient.interceptors.response.use(
  (response) => response,
  (error: AxiosError) => {
    const status = error.response?.status;
    const reqUrl = error.config?.url || '';
    const isAuthLifecycleCall =
      reqUrl.includes('/auth/me') ||
      reqUrl.includes('/auth/login') ||
      reqUrl.includes('/auth/register') ||
      reqUrl.includes('/auth/forgot-password') ||
      reqUrl.includes('/auth/reset-password') ||
      reqUrl.includes('/auth/verify-email') ||
      reqUrl.includes('/auth/change-password');

    if (status === 401 && !isAuthLifecycleCall && typeof window !== 'undefined') {
      window.dispatchEvent(new CustomEvent('auth:unauthorized'));
    }
    return Promise.reject(error);
  },
);

export interface ApiError {
  status_code: number;
  message: string;
  type: string;
  details?: Array<{ field: string; issue: string; type: string }>;
}

export function extractErrorMessage(error: unknown): string {
  if (axios.isAxiosError(error)) {
    const axiosErr = error as AxiosError<{
      success?: boolean;
      error?: ApiError;
      detail?: string | { message?: string };
    }>;
    const details = axiosErr.response?.data?.error?.details;
    if (Array.isArray(details) && details.length > 0 && details[0]?.issue) {
      return details.map((d) => d.issue).join(' ');
    }
    const errMsg = axiosErr.response?.data?.error?.message;
    if (typeof errMsg === 'string') {
      return errMsg;
    }
    if (errMsg && typeof errMsg === 'object' && typeof (errMsg as { message?: string }).message === 'string') {
      return (errMsg as { message: string }).message;
    }
    const detail = axiosErr.response?.data?.detail;
    if (typeof detail === 'string') {
      return detail;
    }
    if (detail && typeof detail === 'object' && typeof detail.message === 'string') {
      return detail.message;
    }
    if (axiosErr.message === 'Network Error') {
      return 'Unable to connect to the backend server. Please verify that FastAPI is running on port 8000.';
    }
    return axiosErr.message;
  }
  if (error instanceof Error) {
    return error.message;
  }
  return 'An unexpected error occurred while communicating with the server.';
}
