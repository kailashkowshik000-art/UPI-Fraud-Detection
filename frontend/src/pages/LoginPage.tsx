import React from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import { AuthShell } from '../components/auth/AuthShell';
import { LoginForm } from '../components/auth/LoginForm';

export const LoginPage: React.FC = () => {
  const navigate = useNavigate();
  const location = useLocation();

  const handleSuccess = () => {
    const state = location.state as { from?: { pathname?: string; search?: string } } | null;
    const fromPath = state?.from?.pathname;
    const isUnsafeRedirect = !fromPath || fromPath === '/unauthorized' || fromPath === '/login' || fromPath === '/register';
    const target = !isUnsafeRedirect
      ? `${fromPath}${state?.from?.search || ''}`
      : '/dashboard';
    navigate(target, { replace: true });
  };

  return (
    <AuthShell
      title="Sign In to Fraud Command"
      subtitle="Enter your registered email address or username to access the investigation platform."
    >
      <LoginForm onSuccess={handleSuccess} />
    </AuthShell>
  );
};
