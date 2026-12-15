import React from 'react';
import { PageHeader } from '../components/common/PageHeader';
import { UserProfile } from '../components/auth/UserProfile';

export const ProfilePage: React.FC = () => {
  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Account Security // Profile"
        title="User Profile & Security Settings"
        description="View your account verification status, update your password, or manage your active session."
      />

      <UserProfile />
    </div>
  );
};
