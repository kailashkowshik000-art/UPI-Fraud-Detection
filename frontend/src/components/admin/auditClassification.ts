import type { AuditLogItem, UserPublic } from '../../types/auth';

const SECURITY_EVENT_PREFIXES = [
  'LOGIN_FAILED',
  'LOGIN_BLOCKED',
  'ACCOUNT_LOCKED',
  'ADMIN_ACCESS_DENIED',
  'ROLE_ACCESS_DENIED',
  'SUSPICIOUS_ACCESS',
  'USER_REVOKED_ALL_SESSIONS',
  'ADMIN_USER_DEACTIVATED',
  'ADMIN_USER_ROLE_CHANGED',
  'PASSWORD_RESET',
  'ADMIN_BOOTSTRAP_BLOCKED',
  'LOCKED_ACCOUNT',
];

const ACCOUNT_CHANGE_EVENTS = new Set([
  'ADMIN_USER_ACTIVATED',
  'ADMIN_USER_DEACTIVATED',
  'ADMIN_USER_ROLE_CHANGED',
  'PASSWORD_CHANGED',
  'PASSWORD_RESET',
  'ADMIN_RECOVERY_APPROVED',
  'ADMIN_RECOVERY_REJECTED',
  'ADMIN_BOOTSTRAPPED',
  'LOCKED_ACCOUNT_UNLOCKED',
]);

export function isSecurityAuditEvent(log: AuditLogItem): boolean {
  if ((log.outcome || '').toUpperCase() === 'DENIED') return true;
  const ev = (log.event_type || '').toUpperCase();
  return SECURITY_EVENT_PREFIXES.some((prefix) => ev.startsWith(prefix));
}

export function isAccountChangeEvent(log: AuditLogItem): boolean {
  return ACCOUNT_CHANGE_EVENTS.has((log.event_type || '').toUpperCase());
}

export function buildUserLookupMap(users: UserPublic[]): Map<number, UserPublic> {
  const map = new Map<number, UserPublic>();
  users.forEach((u) => map.set(u.id, u));
  return map;
}

export function formatUserIdentity(
  userId: number | null | undefined,
  userMap: Map<number, UserPublic>
): string {
  if (userId === null || userId === undefined) return 'System / Unresolved';
  const match = userMap.get(userId);
  return match ? `@${match.username} (#${userId})` : `User #${userId}`;
}

export function roleBadgeStyle(role: string): string {
  const r = (role || 'analyst').toLowerCase();
  if (r === 'admin') return 'bg-cyan/15 text-cyan border-cyan/40';
  if (r === 'analyst') return 'bg-teal/15 text-teal border-teal/40';
  return 'bg-amber/15 text-amber border-amber/40';
}

export function auditOutcomeBadgeVariant(
  outcome: string
): 'RESOLVED' | 'FRAUD' | 'MEDIUM' | 'default' {
  const o = (outcome || '').toUpperCase();
  if (o === 'SUCCESS') return 'RESOLVED';
  if (o === 'DENIED' || o === 'FAILED') return 'FRAUD';
  if (o) return 'MEDIUM';
  return 'default';
}
