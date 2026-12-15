# Stage 11: PostgreSQL Database Setup & Developer Guide
## Step-by-Step Instructions to Configure PostgreSQL, Run Migrations, and Execute Tests

**Project:** Fraud Detection in UPI Transactions Using Machine Learning  
**Stage:** 11 — PostgreSQL Database Integration  
**Tested On:** Windows 11 / PowerShell / PostgreSQL 18.6 x64  

---

## 1. Prerequisites

Ensure the following runtimes and packages are present:
- **Python:** Version 3.14+ (or 3.11+)
- **PostgreSQL:** Version 16+ (Host verified on PostgreSQL 18.6)
- **Python Dependencies:** `fastapi`, `uvicorn`, `pydantic`, `sqlalchemy>=2.0`, `alembic>=1.20`, `psycopg>=3.3`, `python-dotenv`

---

## 2. PostgreSQL Service Verification & Database Creation

In PowerShell, verify that the local PostgreSQL service is running:

```powershell
Get-Service -Name *postgres*
```

### Create Project Databases
Launch `psql` or run via Python to create the primary development and test databases:

```powershell
python -c "
import psycopg
with psycopg.connect('postgresql://postgres:<YOUR_POSTGRES_PASSWORD>@localhost:5432/postgres', autocommit=True) as conn:
    with conn.cursor() as cur:
        for db in ['upi_fraud_detection', 'upi_fraud_detection_test']:
            cur.execute('SELECT 1 FROM pg_database WHERE datname = %s', (db,))
            if not cur.fetchone():
                cur.execute(f'CREATE DATABASE {db};')
                print('Created:', db)
            else:
                print('Exists:', db)
"
```

---

## 3. Environment Variables (`.env`)

Copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

Ensure `.env` matches your local credentials:
```ini
DATABASE_URL=postgresql+psycopg://postgres:<YOUR_POSTGRES_PASSWORD>@localhost:5432/upi_fraud_detection
TEST_DATABASE_URL=postgresql+psycopg://postgres:<YOUR_POSTGRES_PASSWORD>@localhost:5432/upi_fraud_detection_test
APP_ENV=development
DEBUG=False
```

---

## 4. Run Alembic Database Migrations

Apply the initial schema migration (`b4fa422d39da_create_initial_database_tables.py`):

```powershell
# Run migrations on primary development database
python -m alembic upgrade head
```

---

## 5. Seed Model Registry Metadata

Populate the `model_registry` table with our Stage 6/7 frozen model specifications:

```powershell
python -c "
from src.backend.db.database import SessionLocal
from src.backend.db.seed import seed_model_registry
with SessionLocal() as db:
    count = seed_model_registry(db)
    print(f'Seeded {count} models into model_registry.')
"
```

---

## 6. Run the Automated Test Suites

Run the complete test suite (both Stage 10 inference tests and Stage 11 database integration tests):

```powershell
# Run all 31 automated tests
python -m pytest tests/test_backend.py tests/test_database.py -v
```

Expected output:
```
======================= 31 passed in 9.42s =======================
```

---

## 7. Start the FastAPI Production Server

Launch Uvicorn to serve the API locally:

```powershell
python -m uvicorn src.backend.main:app --host 0.0.0.0 --port 8000 --reload
```

Interactive Documentation:
- **Swagger UI:** [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc:** [http://localhost:8000/redoc](http://localhost:8000/redoc)
- **System Health:** [http://localhost:8000/api/v1/health](http://localhost:8000/api/v1/health)
- **Analytics Summary:** [http://localhost:8000/api/v1/analytics/summary](http://localhost:8000/api/v1/analytics/summary)
