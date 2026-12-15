import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Loader2, LogOut } from 'lucide-react';
import { useAuth } from '../../context/AuthContext';

interface LogoutButtonProps {
  className?: string;
  label?: string;
  onAfterLogout?: () => void;
}

export const LogoutButton: React.FC<LogoutButtonProps> = ({
  className = '',
  label = 'Sign Out',
  onAfterLogout,
}) => {
  const { logout } = useAuth();
  const navigate = useNavigate();
  const [loading, setLoading] = useState(false);

  const handleLogout = async () => {
    setLoading(true);
    try {
      await logout();
      onAfterLogout?.();
      navigate('/login', { replace: true });
    } finally {
      setLoading(false);
    }
  };

  return (
    <button
      type="button"
      onClick={handleLogout}
      disabled={loading}
      className={
        className ||
        'inline-flex items-center gap-2 px-3 py-1.5 rounded-sm border border-[#EF5350]/40 bg-[#EF5350]/10 hover:bg-[#EF5350]/20 text-xs font-semibold text-[#EF5350] disabled:opacity-60 transition'
      }
    >
      {loading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <LogOut className="w-3.5 h-3.5" />}
      <span>{loading ? 'Signing out...' : label}</span>
    </button>
  );
};
