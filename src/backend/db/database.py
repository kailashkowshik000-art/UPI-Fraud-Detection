"""
db/database.py — Database Engine and Session Factory
====================================================
Configures the SQLAlchemy 2.0 engine, connection pool, and scoped sessionmaker.
Provides connectivity checks and connection validation for PostgreSQL.
"""

import os
from typing import Dict, Any

if "PSYCOPG_IMPL" not in os.environ:
    try:
        import psycopg_binary._psycopg  # noqa: F401
    except ImportError:
        os.environ["PSYCOPG_IMPL"] = "python"

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, Session
from src.backend.core.config import settings
from src.backend.core.logging_config import logger


def get_engine(db_url: str = settings.DATABASE_URL):
    """Creates a configured SQLAlchemy engine based on the connection dialect."""
    connect_args = {}
    engine_kwargs = {"echo": False}

    if "sqlite" in db_url:
        connect_args["check_same_thread"] = False
    else:
        # PostgreSQL pool configuration
        engine_kwargs["pool_size"] = 10
        engine_kwargs["max_overflow"] = 20
        engine_kwargs["pool_pre_ping"] = True
        engine_kwargs["pool_recycle"] = 1800

    return create_engine(db_url, connect_args=connect_args, **engine_kwargs)


engine = get_engine(settings.DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def check_db_connection() -> Dict[str, Any]:
    """
    Validates database connectivity by executing a SELECT 1 query.
    Returns status dictionary indicating connectivity health.
    """
    try:
        with engine.connect() as conn:
            result = conn.execute(text("SELECT 1")).scalar()
            return {
                "connected": result == 1,
                "database": engine.url.database,
                "driver": engine.driver,
                "error": None
            }
    except Exception as e:
        logger.error(f"Database health check failed: {str(e)}")
        return {
            "connected": False,
            "database": engine.url.database if hasattr(engine.url, "database") else "unknown",
            "driver": engine.driver if hasattr(engine, "driver") else "unknown",
            "error": str(e)
        }
