"""SQLite database connection and schema management."""

import logging
import sqlite3
from pathlib import Path

logger = logging.getLogger(__name__)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS support_tickets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id TEXT UNIQUE NOT NULL,
    customer_name TEXT NOT NULL,
    email TEXT NOT NULL,
    category TEXT NOT NULL,
    subject TEXT NOT NULL,
    message TEXT NOT NULL,
    order_reference TEXT,
    status TEXT NOT NULL DEFAULT 'Open',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tickets_ticket_id ON support_tickets(ticket_id);
CREATE INDEX IF NOT EXISTS idx_tickets_created_at ON support_tickets(created_at);
"""


def get_db(database_path: Path | str) -> sqlite3.Connection:
    """Open a new database connection.

    Args:
        database_path: File path to SQLite database.

    Returns:
        sqlite3.Connection object configured with sqlite3.Row factory.
    """
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(
        database_path,
        detect_types=sqlite3.PARSE_DECLTYPES | sqlite3.PARSE_COLNAMES,
        timeout=10.0,
    )
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(database_path: Path | str) -> None:
    """Initialize SQLite database with schema tables and indexes.

    Args:
        database_path: File path to SQLite database.
    """
    conn = get_db(database_path)
    try:
        with conn:
            conn.executescript(SCHEMA_SQL)
        logger.info("Initialized database schema at %s", database_path)
    finally:
        conn.close()


def close_db(conn: sqlite3.Connection | None) -> None:
    """Close an open database connection safely."""
    if conn:
        try:
            conn.close()
        except sqlite3.Error as err:
            logger.warning("Error closing database connection: %s", err)
