"""Repository for managing support tickets in SQLite."""

import datetime
import re
import secrets
from pathlib import Path
from typing import Any

from support_sphere.persistence.db import get_db

EMAIL_REGEX = re.compile(r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$")

ALLOWED_CATEGORIES = {
    "General Inquiry",
    "Order Tracking",
    "Return Request",
    "Cancellation Request",
    "Technical Support",
    "Billing & Payment",
    "Other",
}


class TicketCreateError(ValueError):
    """Raised when ticket data fails validation."""



class TicketRepository:
    """Data access object for Support Tickets."""

    def __init__(self, database_path: Path | str):
        self.database_path = database_path

    @staticmethod
    def generate_ticket_id() -> str:
        """Generate human-friendly, collision-resistant unique ticket ID."""
        date_str = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d")
        random_suffix = secrets.token_hex(3).upper()
        return f"TCK-{date_str}-{random_suffix}"

    @classmethod
    def validate(
        cls,
        customer_name: str,
        email: str,
        category: str,
        subject: str,
        message: str,
        order_reference: str | None = None,
    ) -> dict[str, Any]:
        """Validate ticket parameters before persistence.

        Raises:
            TicketCreateError: If any validation rule fails.
        """
        # Validate Customer Name
        if not customer_name or not isinstance(customer_name, str) or not customer_name.strip():
            raise TicketCreateError("Customer name is required.")
        customer_name = customer_name.strip()
        if len(customer_name) < 2 or len(customer_name) > 100:
            raise TicketCreateError("Customer name must be between 2 and 100 characters.")

        # Validate Email
        if not email or not isinstance(email, str) or not email.strip():
            raise TicketCreateError("A valid email address is required.")
        email = email.strip()
        if len(email) > 254 or not EMAIL_REGEX.match(email):
            raise TicketCreateError("Please provide a valid email address (e.g. user@example.com).")

        # Validate Category
        if not category or not isinstance(category, str) or not category.strip():
            raise TicketCreateError("Issue category is required.")
        category = category.strip()
        if category not in ALLOWED_CATEGORIES:
            raise TicketCreateError(
                f"Invalid category '{category}'. Allowed: {', '.join(sorted(ALLOWED_CATEGORIES))}"
            )

        # Validate Subject
        if not subject or not isinstance(subject, str) or not subject.strip():
            raise TicketCreateError("Subject is required.")
        subject = subject.strip()
        if len(subject) < 3 or len(subject) > 200:
            raise TicketCreateError("Subject must be between 3 and 200 characters.")

        # Validate Message
        if not message or not isinstance(message, str) or not message.strip():
            raise TicketCreateError("Message description is required.")
        message = message.strip()
        if len(message) < 5 or len(message) > 3000:
            raise TicketCreateError("Message must be between 5 and 3000 characters.")

        # Order Reference (optional)
        clean_order_ref = None
        if order_reference and isinstance(order_reference, str) and order_reference.strip():
            clean_order_ref = order_reference.strip().upper()
            if len(clean_order_ref) > 30:
                clean_order_ref = clean_order_ref[:30]

        return {
            "customer_name": customer_name,
            "email": email,
            "category": category,
            "subject": subject,
            "message": message,
            "order_reference": clean_order_ref,
        }

    def create_ticket(
        self,
        customer_name: str,
        email: str,
        category: str,
        subject: str,
        message: str,
        order_reference: str | None = None,
    ) -> dict[str, Any]:
        """Validate and persist a support ticket into SQLite.

        Returns:
            Dictionary containing the created ticket details.
        """
        validated = self.validate(
            customer_name=customer_name,
            email=email,
            category=category,
            subject=subject,
            message=message,
            order_reference=order_reference,
        )

        ticket_id = self.generate_ticket_id()
        created_at = datetime.datetime.now(datetime.timezone.utc).isoformat()

        conn = get_db(self.database_path)
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO support_tickets (
                        ticket_id, customer_name, email, category,
                        subject, message, order_reference, status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'Open', ?)
                    """,
                    (
                        ticket_id,
                        validated["customer_name"],
                        validated["email"],
                        validated["category"],
                        validated["subject"],
                        validated["message"],
                        validated["order_reference"],
                        created_at,
                    ),
                )
        finally:
            conn.close()

        return {
            "ticket_id": ticket_id,
            "customer_name": validated["customer_name"],
            "email": validated["email"],
            "category": validated["category"],
            "subject": validated["subject"],
            "message": validated["message"],
            "order_reference": validated["order_reference"],
            "status": "Open",
            "created_at": created_at,
        }

    def get_ticket(self, ticket_id: str) -> dict[str, Any] | None:
        """Retrieve a ticket by its unique ticket_id using parameterized query."""
        if not ticket_id or not isinstance(ticket_id, str):
            return None

        conn = get_db(self.database_path)
        try:
            row = conn.execute(
                """
                SELECT ticket_id, customer_name, email, category,
                       subject, message, order_reference, status, created_at
                FROM support_tickets
                WHERE ticket_id = ?
                """,
                (ticket_id.strip(),),
            ).fetchone()
            if row:
                return dict(row)
            return None
        finally:
            conn.close()

    def list_tickets(self, limit: int = 50) -> list[dict[str, Any]]:
        """List recently created support tickets (for demonstration/testing)."""
        conn = get_db(self.database_path)
        try:
            rows = conn.execute(
                """
                SELECT ticket_id, customer_name, email, category,
                       subject, message, order_reference, status, created_at
                FROM support_tickets
                ORDER BY id DESC
                LIMIT ?
                """,
                (max(1, min(limit, 100)),),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()
