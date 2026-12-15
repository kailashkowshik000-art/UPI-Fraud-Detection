import React, { createContext, useCallback, useContext, useEffect, useState } from 'react';
import { authService } from '../services/authService';
import {
  AuthActionResponse,
  LoginPayload,
  RegisterPayload,
  UserPublic,
} from '../types/auth';

interface AuthContextValue {
  user: UserPublic | null;
  isAuthenticated: boolean;
  isLoading: boolean;
  manualLogout: boolean;
  login: (payload: LoginPayload) => Promise<AuthActionResponse>;
  register: (payload: RegisterPayload) => Promise<AuthActionResponse>;
  logout: () => Promise<void>;
  refreshUser: () => Promise<UserPublic | null>;
}

const AuthContext = createContext<AuthContextValue | undefined>(undefined);

export const AuthProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [user, setUser] = useState<UserPublic | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [manualLogout, setManualLogout] = useState<boolean>(false);

  const refreshUser = useCallback(async (): Promise<UserPublic | null> => {
    try {
      const me = await authService.getMe();
      setUser(me);
      return me;
    } catch {
      setUser(null);
      return null;
    }
  }, []);

  useEffect(() => {
    let active = true;
    const hydrate = async () => {
      try {
        const me = await authService.getMe();
        if (active) setUser(me);
      } catch {
        if (active) setUser(null);
      } finally {
        if (active) setIsLoading(false);
      }
    };
    hydrate();

    const handleUnauthorized = () => {
      setUser(null);
    };
    window.addEventListener('auth:unauthorized', handleUnauthorized);

    return () => {
      active = false;
      window.removeEventListener('auth:unauthorized', handleUnauthorized);
    };
  }, []);

  const login = useCallback(async (payload: LoginPayload): Promise<AuthActionResponse> => {
    setManualLogout(false);
    const res = await authService.login(payload);
    if (res.user) {
      setUser(res.user);
    } else {
      await refreshUser();
    }
    return res;
  }, [refreshUser]);

  const register = useCallback(async (payload: RegisterPayload): Promise<AuthActionResponse> => {
    return authService.register(payload);
  }, []);

  const logout = useCallback(async (): Promise<void> => {
    setManualLogout(true);
    try {
      await authService.logout();
    } finally {
      setUser(null);
    }
  }, []);

  return (
    <AuthContext.Provider
      value={{
        user,
        isAuthenticated: Boolean(user),
        isLoading,
        manualLogout,
        login,
        register,
        logout,
        refreshUser,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
};

export const useAuth = (): AuthContextValue => {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error('useAuth must be used within an AuthProvider');
  }
  return ctx;
};
