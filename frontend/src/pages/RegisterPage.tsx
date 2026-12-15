import React from 'react';
import { AuthShell } from '../components/auth/AuthShell';
import { RegisterForm } from '../components/auth/RegisterForm';

export const RegisterPage: React.FC = () => {
  return (
    <AuthShell
      title="Create Investigator Account"
      subtitle="Register a verified account to score transactions, triage fraud alerts, and run ML labs."
    >
      <RegisterForm />
    </AuthShell>
  );
};
