# LIVE GRAPH DATA DIAGNOSTIC REPORT
## UPI Fraud Detection and Intelligence Platform

**Investigation Date**: 2026-12-11  
**Scope**: 3D Transaction Network Graph showing only 2 entities and 1 transaction  
**Current User**: demo_analyst (Demonstration User ID, Role: Analyst)  
**Read-Only**: No database modifications, ownership changes, or RBAC disables performed

---

## 1. ROOT CAUSE

The 3D Transaction Network graph renders only **2 entities** and **1 transaction** due to a **triple-lock of data filters** that progressively narrow the visible dataset:

| Filter Layer | Mechanism | Effect |
|---|---|---|
| **Ownership (SQL)** | `src/backend/api/routes/transactions.py:49-52` — Non-admin users filtered by `owner_user_id == current_user_id` and `owner_user_id IS NOT NULL` | Only transactions owned by the authenticated Analyst are returned; all other users' transactions are excluded |
| **Entity Completeness (Graph)** | `frontend/src/utils/networkGraphBuilder.ts:501-506` — Graph edges require **both** `sender_id` AND `receiver_id`; if either is missing, the transaction becomes a "missing endpoint edge" and produces no node/edge | Transactions without both ID fields are silently dropped from the graph |
| **Performance Caps (UI)** | `frontend/src/utils/networkGraphBuilder.ts:104-105` — Hard caps of 60 nodes / 120 edges; `frontend/src/pages/Dashboard.tsx:109` — `limit: 100` on transaction fetch | Even if data were available, it would be capped; combined with the two prior filters, the result is tiny |

**Why 2 entities + 1 transaction?**

The demonstration Analyst user likely has exactly 1 transaction in PostgreSQL that:

- Has an `owner_user_id` matching the authenticated Analyst (ownership filter passes).
- Has both `sender_id` and `receiver_id` populated (graph edge is created).
- Has a matching prediction record (edge status is classified).

All other transactions are excluded by ownership, or lack one or both of the required sender/receiver fields.

---

## 2. RELEVANT API ENDPOINT

| Endpoint | Purpose | Auth Filter |
|---|---|---|
| `GET /api/v1/transactions` | Fetches transaction records for graph and dashboard | `require_viewer_or_above`; non-admin filtered by `owner_user_id` |
| `GET /api/v1/predictions` | Fetches model predictions matching transactions | `require_viewer_or_above` |
| `GET /api/v1/transactions/{id}` | Full transaction detail with predictions/alerts | Ownership check per transaction |

**Dashboard data fetch** (`Dashboard.tsx:102-127`):

```typescript
const [sumRes, txnsRes, predsRes, alertsRes] = await Promise.all([
  analyticsService.getAnalyticsSummary(),
  transactionService.listTransactions({ limit: 100 }),     // graph source
  predictionHistoryService.listRecentPredictionsPaged(500, {...}),  // graph source
  alertService.listAlerts({ limit: 25 }),
]);
```

---

## 3. SQL QUERY

The query executed by `list_transactions()` for a non-admin user follows this structure:

```sql
SELECT transactions.*
FROM transactions
WHERE owner_user_id IS NOT NULL
  AND owner_user_id = :demo_user_id
ORDER BY id DESC
LIMIT 100 OFFSET 0;
```

Here, `:demo_user_id` represents the authenticated user's ID supplied by the application. It is a documentation placeholder, not a literal database value.

**Additional filters** (optional, from Dashboard query parameters):

- `sender_id`
- `receiver_id`
- `transaction_status`
- `min_amount`
- `max_amount`

**Ownership guard** (enforced in SQL, not application code):

```sql
-- Excluded: owner_user_id IS NULL
-- Excluded: owner_user_id != authenticated_user_id
-- Included: owner_user_id = authenticated_user_id
--            AND owner_user_id IS NOT NULL
```

---

## 4. DATABASE COUNTS (TO BE VERIFIED)

The following counts should be verified against the live PostgreSQL database.

**Important:** Use the authenticated demonstration user's actual database ID when running these queries. Do not assume that the demonstration ID in this report corresponds to a real account.

| Count | SQL Query | Expected Insight |
|---|---|---|
| **Total transactions** | `SELECT COUNT(*) FROM transactions;` | Baseline: how many transactions exist overall |
| **Current user's transactions** | Filter by authenticated user's ID | How many transactions does the Analyst own? |
| **User's transactions with sender + receiver** | Filter by authenticated user's ID and require both IDs to be non-NULL | **Critical**: How many transactions can create graph edges? |
| **User's transactions with NULL owner** | `SELECT COUNT(*) FROM transactions WHERE owner_user_id IS NULL;` | How many are ownerless? |
| **Total predictions** | `SELECT COUNT(*) FROM predictions;` | Baseline: how many model predictions exist |
| **User's matching predictions** | Filter predictions using the authenticated user's transaction IDs | How many predictions match the user's transactions? |

### SQL Verification Queries

Replace `:demo_user_id` with the authenticated user's actual ID using a parameterized query.

**1. Total transactions**

```sql
SELECT COUNT(*)
FROM transactions;
```

**2. Transactions owned by the authenticated Analyst**

```sql
SELECT COUNT(*)
FROM transactions
WHERE owner_user_id = :demo_user_id;
```

**3. Transactions with both sender and receiver IDs**

```sql
SELECT COUNT(*)
FROM transactions
WHERE owner_user_id = :demo_user_id
  AND sender_id IS NOT NULL
  AND receiver_id IS NOT NULL;
```

**4. Transactions without an owner**

```sql
SELECT COUNT(*)
FROM transactions
WHERE owner_user_id IS NULL;
```

**5. Total predictions**

```sql
SELECT COUNT(*)
FROM predictions;
```

**6. Predictions matching the Analyst's transactions**

```sql
SELECT COUNT(*)
FROM predictions
WHERE transaction_id IN (
    SELECT transaction_id
    FROM transactions
    WHERE owner_user_id = :demo_user_id
);
```

**Key metric:** The count in query 3 directly determines the maximum number of transaction edges available to the graph from the user's accessible transactions. If this count is 1, the graph can show at most one transaction edge and its two endpoint entities, assuming no additional graph data is supplied.

---

## 5. DEMONSTRATION USER CONTEXT

For this diagnostic report, the example authenticated user is represented using anonymized demonstration values:

- **Username**: `demo_analyst`
- **User ID**: `DEMO_USER_ID`
- **Role**: Analyst

**RBAC scope:** An Analyst can only see transactions permitted by the application's ownership rules. The `principal_owner_id()` middleware (`auth.py`) obtains the user's ownership scope from the authenticated session.

The SQLAlchemy query in `list_transactions()` applies the ownership filter:

```python
query.filter(
    TransactionModel.owner_user_id.is_not(None),
    TransactionModel.owner_user_id == owner_id,
)
```

Here, `owner_id` is obtained from the authenticated user's session. No real account identifier is included in this documentation.

**No admin bypass:** Admin users (`is_admin_principal`) skip this ownership filter and can access transactions according to the application's administrative permissions.

---

## 6. RBAC FILTERING EXPLANATION

The ownership isolation is enforced at three levels:

| Level | Code Location | Mechanism |
|---|---|---|
| **API Route** | `src/backend/api/routes/transactions.py:45-52` | SQLAlchemy `WHERE owner_user_id == current_user_id` |
| **Transaction Detail** | `src/backend/api/routes/transactions.py:89-96` | Per-transaction 403 check: `txn.owner_user_id != owner_id` |
| **Graph Data** | Indirect: only transactions returned by `list_transactions()` are fed to `buildLiveNetworkGraph()` | Graph never sees transactions belonging to other users |

**Result:** The graph data is automatically scoped to the Analyst's own accessible transactions.

If the Analyst has only one transaction with both `sender_id` and `receiver_id`, the graph can show at most that transaction's sender-to-receiver pair: **2 entities + 1 transaction**.

---

## 7. RECOMMENDED SAFE SOLUTION

**Do not modify database records, ownership rules, or RBAC.**

The following steps are safe investigative and improvement actions.

### Step 1: Verify Database Counts

Run the SQL queries in Section 4 against the live PostgreSQL database to confirm the root cause.

These queries are read-only and should not modify database records.

**Expected outcome:** Query 3 should reveal the true limiting factor. If its result is `1`, the graph result is consistent with the available data and ownership scope.

### Step 2: Check Date Range Filter

The Dashboard `dateRange` state (managed by `useCommandFilter()`) may restrict transactions to a recent window.

Verify:

- Is the date filter set to a narrow window (e.g., `24H`, `7D`)?
- Does switching to `ALL` history display more transactions?
- Are additional filters being applied to the graph's source data?

### Step 3: Graph Inclusivity Enhancement (Future)

If the accessible data scope is sufficient but the graph still shows too few entities, consider enhancing `buildLiveNetworkGraph()` in `networkGraphBuilder.ts` to:

- **Support transactions with missing `sender_id` or `receiver_id`** by creating "Unspecified Sender" / "Unspecified Receiver" nodes. The existing implementation already supports `UNSPEC_SRC:` / `UNSPEC_DST:` keys at lines 508-513.
- Review the performance caps of 60 nodes and 120 edges to determine whether they are appropriate for the expected dataset size.
- Ensure missing endpoint transactions are clearly represented rather than silently omitted.

### Step 4: Preserve RBAC and Ownership Rules

The ownership isolation is a **security feature**, not a bug.

Removing or weakening it would expose other users' transactions to the Analyst and violate the project's RBAC requirements, including:

- Never disable RBAC.
- Preserve user-specific transaction ownership.
- Maintain transaction-level access controls.

---

## 8. INVESTIGATION METHODOLOGY (READ-ONLY)

This diagnosis was produced without modifying database records or code.

1. **Code review:** Reviewed API routes, services, and graph builder.
2. **Traceability analysis:** Traced Dashboard → `transactionService.listTransactions()` → `list_transactions()` SQL filter → `buildLiveNetworkGraph()` edge creation logic.
3. **Ownership chain:** Traced AuthContext → `principal_owner_id()` → SQLAlchemy ownership filter → graph data scope.
4. **No test execution:** System process-spawning limitations prevented running `pytest` or `npx tsc`, but code structure was verified through static analysis.
5. **No frontend rebuild:** Only read-existing-file operations were performed.

---

## VERIFICATION CHECKLIST

| Item | Status |
|---|---|
| Database records untouched | ✅ |
| Ownership rules unchanged | ✅ |
| RBAC disabled | ❌ Not attempted, per security requirements |
| Code modifications (past scope) | ✅ Only the Batch Analysis changes (separate task) |
| Graph API traced | ✅ |
| SQL queries identified | ✅ |
| User ownership filtering documented | ✅ |
| Personal account information anonymized | ✅ |
| Recommended solution is safe (no DB modifications) | ✅ |

---

**End of Report**