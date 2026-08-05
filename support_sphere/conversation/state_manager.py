"""Conversation state and multi-turn session tracking."""

import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ConversationState(str, Enum):
    """Enumeration of active conversation workflow states."""

    IDLE = "IDLE"
    TRACKING_AWAIT_ORDER_ID = "TRACKING_AWAIT_ORDER_ID"
    RETURN_AWAIT_ORDER_ID = "RETURN_AWAIT_ORDER_ID"
    RETURN_AWAIT_REASON = "RETURN_AWAIT_REASON"
    CANCEL_AWAIT_ORDER_ID = "CANCEL_AWAIT_ORDER_ID"


@dataclass
class SessionContext:
    """Stores conversation state and context for an active client session."""

    session_id: str
    state: ConversationState = ConversationState.IDLE
    data: dict[str, Any] = field(default_factory=dict)
    last_activity: float = field(default_factory=time.time)

    def touch(self) -> None:
        """Update last activity timestamp."""
        self.last_activity = time.time()

    def reset(self) -> None:
        """Reset conversation context back to default IDLE state."""
        self.state = ConversationState.IDLE
        self.data.clear()
        self.touch()


class StateManager:
    """Thread-safe manager for isolated client conversation states."""

    def __init__(self, ttl_seconds: int = 3600):
        self._sessions: dict[str, SessionContext] = {}
        self._lock = threading.Lock()
        self.ttl_seconds = ttl_seconds

    def get_or_create_session(self, session_id: str | None = None) -> SessionContext:
        """Retrieve existing session or create a new isolated session."""
        with self._lock:
            self._cleanup_expired()
            if not session_id or not isinstance(session_id, str):
                session_id = str(uuid.uuid4())

            session = self._sessions.get(session_id)
            if not session:
                session = SessionContext(session_id=session_id)
                self._sessions[session_id] = session

            session.touch()
            return session

    def set_state(
        self,
        session_id: str,
        state: ConversationState,
        data: dict[str, Any] | None = None,
    ) -> None:
        """Update state and associated data for a session."""
        with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                session = SessionContext(session_id=session_id)
                self._sessions[session_id] = session

            session.state = state
            if data is not None:
                session.data.update(data)
            session.touch()

    def reset_session(self, session_id: str) -> None:
        """Reset state for a given session."""
        with self._lock:
            session = self._sessions.get(session_id)
            if session:
                session.reset()

    def _cleanup_expired(self) -> None:
        """Remove sessions that have been inactive longer than TTL."""
        now = time.time()
        expired_keys = [
            sid
            for sid, sess in self._sessions.items()
            if (now - sess.last_activity) > self.ttl_seconds
        ]
        for sid in expired_keys:
            del self._sessions[sid]
