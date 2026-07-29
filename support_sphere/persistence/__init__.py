"""Persistence layer for SupportSphere AI."""

from support_sphere.persistence.db import close_db, get_db, init_db
from support_sphere.persistence.ticket_repository import (
    TicketCreateError,
    TicketRepository,
)

__all__ = [
    "TicketCreateError",
    "TicketRepository",
    "close_db",
    "get_db",
    "init_db",
]
