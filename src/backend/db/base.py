"""
db/base.py — SQLAlchemy Declarative Base
========================================
Defines the unified declarative base class for all relational models.
"""

from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy 2.0 ORM models."""
    pass
