"""
Reusable SQLAlchemy database connection manager.
Supports SQLite by default and MySQL/PostgreSQL via TOURISM360_DB_URI environment variable.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine

from config.settings import DATABASE_URI


@lru_cache(maxsize=4)
def get_engine(db_uri: Optional[str] = None) -> Engine:
    """Create and cache a SQLAlchemy engine with safe connection settings."""
    uri = db_uri or DATABASE_URI
    connect_args = {}
    if uri.startswith("sqlite"):
        connect_args = {"check_same_thread": False}

    engine = create_engine(uri, future=True, pool_pre_ping=True, connect_args=connect_args)

    if uri.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.execute("PRAGMA synchronous=NORMAL;")
            cursor.execute("PRAGMA temp_store=MEMORY;")
            cursor.close()

    return engine


def check_database_health(engine: Optional[Engine] = None) -> bool:
    """Verify database connectivity via a lightweight SELECT 1 query."""
    eng = engine or get_engine()
    try:
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False
