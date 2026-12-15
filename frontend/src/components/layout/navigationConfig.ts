import type { LucideIcon } from 'lucide-react';
import {
  Activity,
  AlertTriangle,
  Cpu,
  CreditCard,
  Crosshair,
  FileSearch,
  FileSpreadsheet,
  FlaskConical,
  LayoutDashboard,
  Layers,
  Network,
  Radar,
  Server,
  ShieldCheck,
  Sparkles,
  UserCircle,
} from 'lucide-react';
import type { BreadcrumbItem } from '../common/PageHeader';

export type ShellUserRole = 'admin' | 'analyst' | 'viewer';

export interface NavItemConfig {
  id: string;
  label: string;
  path: string;
  icon: LucideIcon;
  allowedRoles?: ShellUserRole[];
  isAdminAccent?: boolean;
  matchPaths?: string[];
  matchHash?: string;
}

export interface NavGroupConfig {
  id: string;
  label: string;
  sectionType: 'primary' | 'admin';
  items: NavItemConfig[];
}

export const NAV_GROUPS: NavGroupConfig[] = [
  {
    id: 'overview',
    label: 'OVERVIEW',
    sectionType: 'primary',
    items: [
      {
        id: 'dashboard',
        label: 'Dashboard',
        path: '/dashboard',
        icon: LayoutDashboard,
        matchPaths: ['/', '/dashboard'],
      },
    ],
  },
  {
    id: 'transaction-intelligence',
    label: 'TRANSACTION INTELLIGENCE',
    sectionType: 'primary',
    items: [
      {
        id: 'transactions',
        label: 'Transactions',
        path: '/transactions',
        icon: Activity,
      },
      {
        id: 'fraud-detection',
        label: 'Fraud Detection',
        path: '/predict',
        icon: Crosshair,
        allowedRoles: ['admin', 'analyst'],
        matchPaths: ['/predict', '/detect'],
      },
      {
        id: 'batch-analysis',
        label: 'Batch Analysis',
        path: '/batch',
        icon: Layers,
        allowedRoles: ['admin', 'analyst'],
      },
      {
        id: 'transaction-network',
        label: 'Transaction Network',
        path: '/dashboard#transaction-network',
        icon: Network,
        matchPaths: ['/', '/dashboard'],
        matchHash: '#transaction-network',
      },
      {
        id: 'payment-instruments',
        label: 'Payment Instruments',
        path: '/instruments',
        icon: CreditCard,
        matchPaths: ['/instruments', '/payment-instruments'],
      },
    ],
  },
  {
    id: 'data-ml',
    label: 'DATA & MACHINE LEARNING',
    sectionType: 'primary',
    items: [
      {
        id: 'dataset-studio',
        label: 'Dataset Studio',
        path: '/datasets',
        icon: FileSpreadsheet,
        allowedRoles: ['admin', 'analyst'],
      },
      {
        id: 'supervised-learning',
        label: 'Supervised Learning',
        path: '/supervised',
        icon: FlaskConical,
        allowedRoles: ['admin', 'analyst'],
      },
      {
        id: 'unsupervised-learning',
        label: 'Unsupervised Learning',
        path: '/unsupervised',
        icon: Radar,
        allowedRoles: ['admin', 'analyst'],
      },
      {
        id: 'model-analytics',
        label: 'Model Analytics',
        path: '/models',
        icon: Cpu,
      },
      {
        id: 'explainability',
        label: 'Explainability',
        path: '/explain',
        icon: Sparkles,
        allowedRoles: ['admin', 'analyst'],
        matchPaths: ['/explain', '/explainability'],
      },
    ],
  },
  {
    id: 'investigations',
    label: 'INVESTIGATIONS',
    sectionType: 'primary',
    items: [
      {
        id: 'investigations',
        label: 'Investigations',
        path: '/investigations',
        icon: FileSearch,
        matchPaths: ['/investigations'],
      },
      {
        id: 'fraud-alerts',
        label: 'Fraud Alerts',
        path: '/alerts',
        icon: AlertTriangle,
      },
    ],
  },
  {
    id: 'administration',
    label: 'ADMINISTRATION',
    sectionType: 'admin',
    items: [
      {
        id: 'system-status',
        label: 'System Status',
        path: '/status',
        icon: Server,
      },
      {
        id: 'user-management',
        label: 'User Management',
        path: '/admin',
        icon: ShieldCheck,
        allowedRoles: ['admin'],
        isAdminAccent: true,
        matchPaths: ['/admin'],
      },
      {
        id: 'profile',
        label: 'User Profile',
        path: '/profile',
        icon: UserCircle,
      },
    ],
  },
];

export function filterNavGroupsByRole(role: string): NavGroupConfig[] {
  const normalized = (role || 'analyst').toLowerCase() as ShellUserRole;
  return NAV_GROUPS.map((group) => ({
    ...group,
    items: group.items.filter(
      (item) => !item.allowedRoles || item.allowedRoles.includes(normalized)
    ),
  })).filter((group) => group.items.length > 0);
}

export function isNavItemActive(
  item: NavItemConfig,
  pathname: string,
  hash: string
): boolean {
  if (item.id === 'dashboard') {
    return (
      (pathname === '/dashboard' || pathname === '/') &&
      hash !== '#transaction-network'
    );
  }
  if (item.id === 'transaction-network') {
    return (
      pathname === '/network' ||
      ((pathname === '/dashboard' || pathname === '/') && hash === '#transaction-network')
    );
  }
  if (item.id === 'investigations') {
    return pathname === '/investigations' || pathname.startsWith('/investigations/');
  }
  if (item.id === 'user-management') {
    return pathname === '/admin' || pathname.startsWith('/admin/');
  }
  if (item.matchPaths && item.matchPaths.includes(pathname)) {
    return true;
  }
  return pathname === item.path;
}

export interface RouteMeta {
  title: string;
  section: string;
  pageContext: string;
  breadcrumbs: BreadcrumbItem[];
  supportsDateFilter: boolean;
}

export function getRouteMeta(pathname: string, hash: string): RouteMeta {
  if (
    pathname === '/network' ||
    ((pathname === '/' || pathname === '/dashboard') && hash === '#transaction-network')
  ) {
    return {
      title: 'Transaction Network',
      section: 'Transaction Intelligence',
      pageContext: '3D entity cluster and payment flow visualization',
      breadcrumbs: [
        { label: 'Workspace', to: '/dashboard' },
        { label: 'Transaction Intelligence' },
        { label: 'Transaction Network' },
      ],
      supportsDateFilter: pathname !== '/network',
    };
  }

  if (pathname === '/' || pathname === '/dashboard') {
    return {
      title: 'Dashboard',
      section: 'Overview',
      pageContext: 'Command summary, 3D network telemetry, and live risk scoring',
      breadcrumbs: [
        { label: 'Workspace', to: '/dashboard' },
        { label: 'Overview' },
        { label: 'Dashboard' },
      ],
      supportsDateFilter: true,
    };
  }

  if (pathname === '/transactions') {
    return {
      title: 'Transactions',
      section: 'Transaction Intelligence',
      pageContext: 'Owner-scoped transaction ledger and risk search',
      breadcrumbs: [
        { label: 'Workspace', to: '/dashboard' },
        { label: 'Transaction Intelligence' },
        { label: 'Transactions' },
      ],
      supportsDateFilter: false,
    };
  }

  if (pathname === '/predict' || pathname === '/detect') {
    return {
      title: 'Fraud Detection',
      section: 'Transaction Intelligence',
      pageContext: 'Real-time calibrated transaction risk scoring and explanation',
      breadcrumbs: [
        { label: 'Workspace', to: '/dashboard' },
        { label: 'Transaction Intelligence' },
        { label: 'Fraud Detection' },
      ],
      supportsDateFilter: false,
    };
  }

  if (pathname === '/batch') {
    return {
      title: 'Batch Analysis',
      section: 'Transaction Intelligence',
      pageContext: 'Multi-transaction CSV scoring queue and triage export',
      breadcrumbs: [
        { label: 'Workspace', to: '/dashboard' },
        { label: 'Transaction Intelligence' },
        { label: 'Batch Analysis' },
      ],
      supportsDateFilter: false,
    };
  }

  if (pathname === '/instruments' || pathname === '/payment-instruments') {
    return {
      title: 'Payment Instruments',
      section: 'Transaction Intelligence',
      pageContext: 'UPI rail telemetry and instrument risk distribution',
      breadcrumbs: [
        { label: 'Workspace', to: '/dashboard' },
        { label: 'Transaction Intelligence' },
        { label: 'Payment Instruments' },
      ],
      supportsDateFilter: false,
    };
  }

  if (pathname === '/datasets') {
    return {
      title: 'Dataset Studio',
      section: 'Data & Machine Learning',
      pageContext: 'CSV inspection, schema diagnostics, cleaning, and export',
      breadcrumbs: [
        { label: 'Workspace', to: '/dashboard' },
        { label: 'Data & Machine Learning' },
        { label: 'Dataset Studio' },
      ],
      supportsDateFilter: false,
    };
  }

  if (pathname === '/supervised') {
    return {
      title: 'Supervised Learning',
      section: 'Data & Machine Learning',
      pageContext: 'Labelled fraud model training, PR/ROC curves, and comparison',
      breadcrumbs: [
        { label: 'Workspace', to: '/dashboard' },
        { label: 'Data & Machine Learning' },
        { label: 'Supervised Learning' },
      ],
      supportsDateFilter: false,
    };
  }

  if (pathname === '/unsupervised') {
    return {
      title: 'Unsupervised Learning',
      section: 'Data & Machine Learning',
      pageContext: 'Outlier detection, clustering, and anomalous pattern review',
      breadcrumbs: [
        { label: 'Workspace', to: '/dashboard' },
        { label: 'Data & Machine Learning' },
        { label: 'Unsupervised Learning' },
      ],
      supportsDateFilter: false,
    };
  }

  if (pathname === '/models') {
    return {
      title: 'Model Analytics',
      section: 'Data & Machine Learning',
      pageContext: 'Model checkpoints, operating thresholds, and validation metrics',
      breadcrumbs: [
        { label: 'Workspace', to: '/dashboard' },
        { label: 'Data & Machine Learning' },
        { label: 'Model Analytics' },
      ],
      supportsDateFilter: false,
    };
  }

  if (pathname === '/explain' || pathname === '/explainability') {
    return {
      title: 'Explainability',
      section: 'Data & Machine Learning',
      pageContext: 'TreeSHAP driver attribution and plain-English investigative findings',
      breadcrumbs: [
        { label: 'Workspace', to: '/dashboard' },
        { label: 'Data & Machine Learning' },
        { label: 'Explainability' },
      ],
      supportsDateFilter: false,
    };
  }

  if (pathname.startsWith('/investigations/')) {
    const rawId = pathname.slice('/investigations/'.length);
    const decodedId = rawId ? decodeURIComponent(rawId) : 'Case';
    return {
      title: `Investigation ${decodedId}`,
      section: 'Investigations',
      pageContext: `Transaction case dossier for ${decodedId}`,
      breadcrumbs: [
        { label: 'Workspace', to: '/dashboard' },
        { label: 'Investigations', to: '/investigations' },
        { label: decodedId },
      ],
      supportsDateFilter: false,
    };
  }

  if (pathname === '/investigations') {
    return {
      title: 'Investigations',
      section: 'Investigations',
      pageContext: 'Case queue, SHAP evidence review, and entity context',
      breadcrumbs: [
        { label: 'Workspace', to: '/dashboard' },
        { label: 'Investigations' },
      ],
      supportsDateFilter: false,
    };
  }

  if (pathname === '/alerts') {
    return {
      title: 'Fraud Alerts',
      section: 'Investigations',
      pageContext: 'Active risk alert triage queue and resolution workflow',
      breadcrumbs: [
        { label: 'Workspace', to: '/dashboard' },
        { label: 'Investigations' },
        { label: 'Fraud Alerts' },
      ],
      supportsDateFilter: false,
    };
  }

  if (pathname === '/status') {
    return {
      title: 'System Status',
      section: 'Administration',
      pageContext: 'Backend API health, PostgreSQL status, and inference runtime',
      breadcrumbs: [
        { label: 'Workspace', to: '/dashboard' },
        { label: 'Administration' },
        { label: 'System Status' },
      ],
      supportsDateFilter: false,
    };
  }

  if (pathname === '/admin' || pathname.startsWith('/admin/')) {
    return {
      title: 'User Management',
      section: 'Administration',
      pageContext: 'RBAC governance, account status controls, and audit logs',
      breadcrumbs: [
        { label: 'Workspace', to: '/dashboard' },
        { label: 'Administration' },
        { label: 'User Management' },
      ],
      supportsDateFilter: false,
    };
  }

  if (pathname === '/profile') {
    return {
      title: 'User Profile & Security',
      section: 'Account',
      pageContext: 'Session management, password updates, and verification status',
      breadcrumbs: [
        { label: 'Workspace', to: '/dashboard' },
        { label: 'Account' },
        { label: 'User Profile' },
      ],
      supportsDateFilter: false,
    };
  }

  if (pathname === '/unauthorized') {
    return {
      title: 'Access Restricted',
      section: 'Security',
      pageContext: 'Role authorization verification',
      breadcrumbs: [
        { label: 'Workspace', to: '/dashboard' },
        { label: 'Access Restricted' },
      ],
      supportsDateFilter: false,
    };
  }

  return {
    title: 'UPI Fraud Intelligence',
    section: 'Workspace',
    pageContext: 'AI-Powered Transaction Risk & Investigation Centre',
    breadcrumbs: [{ label: 'Workspace', to: '/dashboard' }],
    supportsDateFilter: false,
  };
}
