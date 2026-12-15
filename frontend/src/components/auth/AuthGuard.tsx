import React from 'react';
import { Navigate, useLocation } from 'react-router-dom';
import { useAuth } from '../../context/AuthContext';
import { LoadingSpinner } from '../common/LoadingSpinner';

interface AuthGuardProps {
  children: React.ReactNode;
}

export const AuthGuard: React.FC<AuthGuardProps> = ({ children }) => {
  const { isAuthenticated, isLoading, manualLogout } = useAuth();
  const location = useLocation();

  if (isLoading) {
    return (
      <div className="min-h-screen bg-[#071321] flex items-center justify-center">
        <LoadingSpinner message="Verifying active session..." />
      </div>
    );
  }

  if (!isAuthenticated) {
    const preserveFrom = !manualLogout && location.pathname !== '/unauthorized';
    return (
      <Navigate
        to="/login"
        replace
        state={preserveFrom ? { from: location } : undefined}
      />
    );
  }

  return <>{children}</>;
};
