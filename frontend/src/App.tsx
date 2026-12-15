import React, { Suspense, lazy } from 'react';
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { AppLayout } from './components/layout/AppLayout';
import { LoadingSpinner } from './components/common/LoadingSpinner';
import { ToastProvider } from './components/common/ToastProvider';
import { CommandFilterProvider } from './context/CommandFilterContext';
import { AuthProvider } from './context/AuthContext';
import { AuthGuard } from './components/auth/AuthGuard';
import { RoleGuard } from './components/auth/RoleGuard';
import { PublicRoute } from './components/auth/PublicRoute';

// Public Authentication Pages
const LoginPage = lazy(() => import('./pages/LoginPage').then((m) => ({ default: m.LoginPage })));
const RegisterPage = lazy(() => import('./pages/RegisterPage').then((m) => ({ default: m.RegisterPage })));
const ForgotPasswordPage = lazy(() => import('./pages/ForgotPasswordPage').then((m) => ({ default: m.ForgotPasswordPage })));
const ResetPasswordPage = lazy(() => import('./pages/ResetPasswordPage').then((m) => ({ default: m.ResetPasswordPage })));
const VerifyEmailPage = lazy(() => import('./pages/VerifyEmailPage').then((m) => ({ default: m.VerifyEmailPage })));
const RecoverUsernamePage = lazy(() => import('./pages/RecoverUsernamePage').then((m) => ({ default: m.RecoverUsernamePage })));
const AccountRecoveryPage = lazy(() => import('./pages/AccountRecoveryPage').then((m) => ({ default: m.AccountRecoveryPage })));

// Protected AML & ML Workspace Pages
const Dashboard = lazy(() => import('./pages/Dashboard').then((m) => ({ default: m.Dashboard })));
const FraudDetection = lazy(() => import('./pages/FraudDetection').then((m) => ({ default: m.FraudDetection })));
const BatchAnalysis = lazy(() => import('./pages/BatchAnalysis').then((m) => ({ default: m.BatchAnalysis })));
const DatasetManagement = lazy(() => import('./pages/DatasetManagement').then((m) => ({ default: m.DatasetManagement })));
const SupervisedLab = lazy(() => import('./pages/SupervisedLab').then((m) => ({ default: m.SupervisedLab })));
const UnsupervisedLab = lazy(() => import('./pages/UnsupervisedLab').then((m) => ({ default: m.UnsupervisedLab })));
const Transactions = lazy(() => import('./pages/Transactions').then((m) => ({ default: m.Transactions })));
const Investigations = lazy(() => import('./pages/Investigations').then((m) => ({ default: m.Investigations })));
const Alerts = lazy(() => import('./pages/Alerts').then((m) => ({ default: m.Alerts })));
const Explainability = lazy(() => import('./pages/Explainability').then((m) => ({ default: m.Explainability })));
const ModelAnalytics = lazy(() => import('./pages/ModelAnalytics').then((m) => ({ default: m.ModelAnalytics })));
const PaymentInstruments = lazy(() => import('./pages/PaymentInstruments').then((m) => ({ default: m.PaymentInstruments })));
const TransactionNetwork = lazy(() => import('./pages/TransactionNetwork').then((m) => ({ default: m.TransactionNetwork })));
const SystemStatus = lazy(() => import('./pages/SystemStatus').then((m) => ({ default: m.SystemStatus })));
const ProfilePage = lazy(() => import('./pages/ProfilePage').then((m) => ({ default: m.ProfilePage })));
const AdminDashboardPage = lazy(() => import('./pages/AdminDashboardPage').then((m) => ({ default: m.AdminDashboardPage })));
const UnauthorizedPage = lazy(() => import('./pages/UnauthorizedPage').then((m) => ({ default: m.UnauthorizedPage })));

const RouteFallback = () => (
  <div className="flex min-h-[60vh] items-center justify-center">
    <LoadingSpinner message="Loading Intelligence Module..." />
  </div>
);

export const App: React.FC = () => {
  return (
    <BrowserRouter>
      <AuthProvider>
        <ToastProvider>
          <Suspense fallback={<RouteFallback />}>
          <Routes>
            {/* Public Authentication Routes */}
            <Route
              path="/login"
              element={
                <PublicRoute>
                  <LoginPage />
                </PublicRoute>
              }
            />
            <Route
              path="/register"
              element={
                <PublicRoute>
                  <RegisterPage />
                </PublicRoute>
              }
            />
            <Route path="/forgot-password" element={<ForgotPasswordPage />} />
            <Route path="/reset-password" element={<ResetPasswordPage />} />
            <Route path="/verify-email" element={<VerifyEmailPage />} />
            <Route path="/recover-username" element={<RecoverUsernamePage />} />
            <Route path="/account-recovery" element={<AccountRecoveryPage />} />

            {/* Protected Application Shell Routes */}
            <Route
              path="/*"
              element={
                <AuthGuard>
                  <CommandFilterProvider>
                    <AppLayout>
                      <Suspense fallback={<RouteFallback />}>
                        <Routes>
                          <Route path="/" element={<Navigate to="/dashboard" replace />} />
                          <Route path="/dashboard" element={<Dashboard />} />
                          <Route
                            path="/predict"
                            element={
                              <RoleGuard allowedRoles={['admin', 'analyst']}>
                                <FraudDetection />
                              </RoleGuard>
                            }
                          />
                          <Route
                            path="/detect"
                            element={
                              <RoleGuard allowedRoles={['admin', 'analyst']}>
                                <FraudDetection />
                              </RoleGuard>
                            }
                          />
                          <Route
                            path="/batch"
                            element={
                              <RoleGuard allowedRoles={['admin', 'analyst']}>
                                <BatchAnalysis />
                              </RoleGuard>
                            }
                          />
                          <Route
                            path="/datasets"
                            element={
                              <RoleGuard allowedRoles={['admin', 'analyst']}>
                                <DatasetManagement />
                              </RoleGuard>
                            }
                          />
                          <Route
                            path="/supervised"
                            element={
                              <RoleGuard allowedRoles={['admin', 'analyst']}>
                                <SupervisedLab />
                              </RoleGuard>
                            }
                          />
                          <Route
                            path="/unsupervised"
                            element={
                              <RoleGuard allowedRoles={['admin', 'analyst']}>
                                <UnsupervisedLab />
                              </RoleGuard>
                            }
                          />
                          <Route path="/transactions" element={<Transactions />} />
                          <Route path="/investigations" element={<Investigations />} />
                          <Route path="/investigations/:transactionId" element={<Investigations />} />
                          <Route path="/alerts" element={<Alerts />} />
                          <Route
                            path="/explain"
                            element={
                              <RoleGuard allowedRoles={['admin', 'analyst']}>
                                <Explainability />
                              </RoleGuard>
                            }
                          />
                          <Route
                            path="/explainability"
                            element={
                              <RoleGuard allowedRoles={['admin', 'analyst']}>
                                <Explainability />
                              </RoleGuard>
                            }
                          />
                          <Route path="/models" element={<ModelAnalytics />} />
                          <Route path="/network" element={<TransactionNetwork />} />
                          <Route path="/instruments" element={<PaymentInstruments />} />
                          <Route path="/payment-instruments" element={<PaymentInstruments />} />
                          <Route path="/status" element={<SystemStatus />} />
                          <Route path="/profile" element={<ProfilePage />} />
                          <Route
                            path="/admin"
                            element={
                              <RoleGuard allowedRoles={['admin']}>
                                <AdminDashboardPage />
                              </RoleGuard>
                            }
                          />
                          <Route
                            path="/admin/*"
                            element={
                              <RoleGuard allowedRoles={['admin']}>
                                <AdminDashboardPage />
                              </RoleGuard>
                            }
                          />
                          <Route path="/unauthorized" element={<UnauthorizedPage />} />
                          <Route path="*" element={<Navigate to="/dashboard" replace />} />
                        </Routes>
                      </Suspense>
                    </AppLayout>
                  </CommandFilterProvider>
                </AuthGuard>
              }
            />
          </Routes>
          </Suspense>
        </ToastProvider>
      </AuthProvider>
    </BrowserRouter>
  );
};

export default App;
