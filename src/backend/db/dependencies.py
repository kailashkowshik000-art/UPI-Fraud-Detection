"""
db/dependencies.py — FastAPI Database Session Dependency
========================================================
Provides scoped SQLAlchemy database sessions via dependency injection.
Guarantees transaction rollback on unhandled exceptions and proper session teardown.
"""

from typing import Generator
from sqlalchemy.orm import Session
from src.backend.db.database import SessionLocal
from src.backend.core.logging_config import logger


def get_db() -> Generator[Session, None, None]:
    """
    FastAPI dependency yielding a thread-local database session.
    Automatically closes the session upon request termination.
    """
    db = SessionLocal()
    try:
        yield db
    except Exception as e:
        db.rollback()
        logger.error(f"Database transaction rolled back due to error: {str(e)}")
        raise
    finally:
        db.close()
