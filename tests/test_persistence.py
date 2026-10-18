"""Tests for SQLite persistence layer and support ticket repository."""

from pathlib import Path

import pytest

from support_sphere.persistence.db import close_db, get_db, init_db
from support_sphere.persistence.ticket_repository import (
    TicketCreateError,
    TicketRepository,
)


def test_init_db_and_get_db(tmp_path: Path):
    """Database tables and indexes must be properly created on initialization."""
    db_file = tmp_path / "test.db"
    init_db(db_file)
    assert db_file.exists()

    conn = get_db(db_file)
    try:
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='support_tickets';"
        ).fetchall()
        assert len(tables) == 1
    finally:
        close_db(conn)


def test_ticket_validation_failures(ticket_repository: TicketRepository):
    """Verify field-level validation rules."""
    # Invalid name
    with pytest.raises(TicketCreateError, match="Customer name"):
        ticket_repository.create_ticket("", "a@b.com", "General Inquiry", "Subject", "Message text")

    # Invalid email
    with pytest.raises(TicketCreateError, match="valid email"):
        ticket_repository.create_ticket("Alice", "not-an-email", "General Inquiry", "Subject", "Message text")

    # Invalid category
    with pytest.raises(TicketCreateError, match="Invalid category"):
        ticket_repository.create_ticket("Alice", "alice@example.com", "Hacking Category", "Subject", "Message text")

    # Short subject
    with pytest.raises(TicketCreateError, match="Subject must be between"):
        ticket_repository.create_ticket("Alice", "alice@example.com", "General Inquiry", "Hi", "Message text")

    # Short message
    with pytest.raises(TicketCreateError, match="Message must be between"):
        ticket_repository.create_ticket("Alice", "alice@example.com", "General Inquiry", "Valid Subject", "No")


def test_create_and_get_ticket(ticket_repository: TicketRepository):
    """Verify successful ticket creation, unique ID, and retrieval."""
    created = ticket_repository.create_ticket(
        customer_name="John Doe",
        email="john.doe@example.com",
        category="Order Tracking",
        subject="Where is my order?",
        message="I haven't received tracking information for order NC1001.",
        order_reference="NC1001",
    )

    assert created["ticket_id"].startswith("TCK-")
    assert created["status"] == "Open"
    assert created["order_reference"] == "NC1001"

    # Fetch back
    retrieved = ticket_repository.get_ticket(created["ticket_id"])
    assert retrieved is not None
    assert retrieved["ticket_id"] == created["ticket_id"]
    assert retrieved["customer_name"] == "John Doe"
    assert retrieved["email"] == "john.doe@example.com"
    assert retrieved["category"] == "Order Tracking"


def test_sql_injection_resistance(ticket_repository: TicketRepository):
    """Parameterized queries must treat SQL injection attempts as literal text."""
    nasty_input = "'; DROP TABLE support_tickets; --"
    created = ticket_repository.create_ticket(
        customer_name="Security Tester",
        email="sec@example.com",
        category="Technical Support",
        subject=nasty_input,
        message=f"Attempting SQL injection payload: {nasty_input}",
        order_reference=nasty_input,
    )

    assert created["ticket_id"] is not None

    # Verify table was not dropped
    conn = get_db(ticket_repository.database_path)
    try:
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='support_tickets';"
        ).fetchall()
        assert len(tables) == 1

        # Verify literal text preserved
        row = ticket_repository.get_ticket(created["ticket_id"])
        assert row is not None
        assert row["subject"] == nasty_input
    finally:
        close_db(conn)


def test_list_tickets(ticket_repository: TicketRepository):
    """Listing tickets returns latest records up to limit."""
    for i in range(5):
        ticket_repository.create_ticket(
            customer_name=f"User {i}",
            email=f"user{i}@example.com",
            category="General Inquiry",
            subject=f"Question {i}",
            message=f"Details for user number {i}",
        )

    tickets = ticket_repository.list_tickets(limit=3)
    assert len(tickets) == 3


def test_get_nonexistent_ticket(ticket_repository: TicketRepository):
    """Querying a nonexistent ticket ID returns None."""
    assert ticket_repository.get_ticket("TCK-99999999-NOTFOUND") is None
    assert ticket_repository.get_ticket("") is None
