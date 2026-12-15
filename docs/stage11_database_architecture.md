# Stage 11: Database Architecture Documentation
## Relational PostgreSQL Architecture for UPI Fraud Detection

**Project:** Fraud Detection in UPI Transactions Using Machine Learning  
**Stage:** 11 — PostgreSQL Database Integration  
**Status:** Complete & Fully Validated (31/31 Automated Tests Passed)  
**Database Engine:** PostgreSQL 18.6 / SQLAlchemy 2.0.52 / psycopg 3.3.9  
**Migration Manager:** Alembic 1.20.1  

---

## 1. Executive Summary & Design Principles

The Stage 11 database architecture provides high-performance, ACID-compliant relational persistence for the UPI Fraud Detection system. It bridges the stateless Stage 10 FastAPI inference engine with persistent audit logging, prediction tracking, fraud alert lifecycle management, and analytics aggregation.

### Core Architectural Principles
1. **Decoupled Inference and Persistence:** Machine learning inference remains purely algorithmic and in-memory. Relational persistence occurs post-prediction within atomic transactions.
2. **Normalized Transaction Storage:** Rather than storing all 47 ephemeral machine learning features (e.g. transient velocity ratios), the `transactions` table stores core banking and audit attributes (`transaction_id`, amount, timestamp, sender/receiver IDs, channel, status).
3. **Immutable Prediction History:** Model predictions are recorded as append-only coordinates ($f(x)$, $\hat{p}_{\text{cal}}$, $t^*$, predicted class, risk tier, latency) tied to model versioning.
4. **Investigative Alert Lifecycle:** Suspicious transactions meeting risk criteria ($p_{\text{cal}} \ge t^*$ or `CRITICAL`/`HIGH` risk) trigger `fraud_alerts` with lifecycle transitions (`OPEN` $\rightarrow$ `UNDER_REVIEW` $\rightarrow$ `RESOLVED` / `FALSE_POSITIVE`).
5. **Fail-Safe Integrity:** Database operations execute in scoped sessions with automatic rollback on error. A database failure returns an HTTP 500 error rather than silently reporting false success.

---

## 2. System Topology & Connection Architecture

The database tier is integrated via SQLAlchemy 2.0 with connection pooling and FastAPI dependency injection.

```mermaid
flowchart TD
    Client["Client / PSP / API Consumer"] -->|POST /predict\nPOST /predict/batch| Router["FastAPI Router"]
    
    subgraph EngineTier ["ML Inference Engine (In-Memory)"]
        Router --> Preproc["PreprocessingService\n(RobustScaler + Dummies)"]
        Preproc --> Model["Frozen ML Model\n(LightGBM / CatBoost)"]
        Model --> Calibrator["Platt Calibrator\n(Sigmoid Mapping)"]
        Calibrator --> Threshold["Stage 7 Decision Rule\n(t* = 0.16 / 0.95)"]
    end

    Threshold --> PredResponse["SinglePredictionResponse"]

    subgraph PersistenceTier ["Persistence Layer (SQLAlchemy 2.x)"]
        PredResponse --> PersistService["PersistenceService"]
        PersistService --> Session["Scoped Session\n(get_db Dependency)"]
        Session --> Pool["Connection Pool\n(pool_size=10, max_overflow=20)"]
    end

    subgraph RelationalDB ["PostgreSQL Database (upi_fraud_detection)"]
        Pool --> T_Txn[("transactions")]
        Pool --> T_Pred[("predictions")]
        Pool --> T_Alert[("fraud_alerts")]
        Pool --> T_Reg[("model_registry")]
        Pool --> T_Log[("system_logs")]
    end
```

---

## 3. Connection Management & Session Lifecycle

### 3.1. Engine & Pool Configuration
Implemented in `src/backend/db/database.py`:
- **Driver:** `psycopg` (Version 3.3.9 binary).
- **Pool Size:** 10 persistent connections (`pool_size=10`).
- **Max Overflow:** Up to 20 temporary burst connections (`max_overflow=20`).
- **Connection Pre-Ping:** `pool_pre_ping=True` ensures stale or dropped TCP sockets are tested before being leased to a request thread.
- **Connection Recycling:** `pool_recycle=1800` (recycles connections older than 30 minutes).

### 3.2. Dependency Injection (`db/dependencies.py`)
FastAPI routes receive database sessions via `Depends(get_db)`:
```python
def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    except Exception as e:
        db.rollback()
        logger.error(f"Transaction rolled back: {str(e)}")
        raise
    finally:
        db.close()
```

---

## 4. Environment Configuration

Database connection strings are read via `python-dotenv` from `.env`, defaulting to local PostgreSQL:
```ini
DATABASE_URL=postgresql+psycopg://postgres:<YOUR_POSTGRES_PASSWORD>@localhost:5432/upi_fraud_detection
TEST_DATABASE_URL=postgresql+psycopg://postgres:<YOUR_POSTGRES_PASSWORD>@localhost:5432/upi_fraud_detection_test
```
The file `.env` is excluded from git tracking via `.gitignore`. A sanitized template is provided in `.env.example`.

---

## 5. Security & Academic Boundary Safeguards

1. **No External Interventions:** Suspicious transactions generate investigative alerts in `fraud_alerts`. No automated account freezes or payment rail cancellations are executed.
2. **Metadata Shielding:** Audit metadata (`transaction_id`, `sender_id`, etc.) is recorded exclusively in the database and never fed to machine learning feature matrices.
3. **Academic Disclaimer:** All analytics endpoints include the explicit synthetic research disclaimer.
