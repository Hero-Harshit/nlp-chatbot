"""Edge case and branch coverage tests to ensure >=90% overall application coverage."""

from pathlib import Path

import pytest

from support_sphere.config import ProductionConfig, get_config
from support_sphere.conversation.order_service import OrderService
from support_sphere.conversation.state_manager import ConversationState, StateManager
from support_sphere.conversation.workflows import WorkflowHandler, is_exit_command
from support_sphere.nlp.dataset_loader import compute_data_hash
from support_sphere.persistence.db import close_db
from support_sphere.persistence.ticket_repository import (
    TicketCreateError,
    TicketRepository,
)


def test_production_config_validation(monkeypatch):
    """ProductionConfig.validate() should enforce a secure SECRET_KEY."""
    monkeypatch.setenv("SECRET_KEY", "default-dev-key")
    with pytest.raises(ValueError, match="SECRET_KEY must be provided"):
        ProductionConfig.validate()

    monkeypatch.setenv("SECRET_KEY", "super-secret-production-token-999")
    # Should not raise
    ProductionConfig.validate()


def test_get_config_helper(monkeypatch):
    """get_config retrieves correct config subclass."""
    monkeypatch.setenv("FLASK_ENV", "production")
    cfg = get_config()
    assert cfg == ProductionConfig

    monkeypatch.setenv("FLASK_ENV", "unknown_env")
    cfg_dev = get_config()
    assert cfg_dev.__name__ == "DevelopmentConfig"


def test_order_service_edge_cases(tmp_path: Path):
    """Test OrderService methods on missing files, None order IDs, and validation."""
    empty_file = tmp_path / "empty_orders.json"
    svc = OrderService(empty_file)
    assert len(svc.orders) == 0

    assert svc.extract_order_id(None) is None
    assert svc.is_valid_order_id_format("NC1001") is True
    assert svc.is_valid_order_id_format("BAD_FORMAT") is False
    assert svc.is_valid_order_id_format(None) is False
    assert svc.get_order(None) is None


def test_workflow_handler_all_branches(
    order_service: OrderService,
    ticket_repository: TicketRepository,
):
    """Exercise all branch conditions in WorkflowHandler."""
    wh = WorkflowHandler(order_service, ticket_repository)
    sm = StateManager()

    # is_exit_command
    assert is_exit_command("") is False
    assert is_exit_command("quit") is True
    assert is_exit_command("nevermind") is True

    # Unknown active state resets to IDLE
    sess = sm.get_or_create_session("sess-unknown-state")
    sess.state = "NONEXISTENT_STATE"
    res_none = wh.handle_active_state(sess, "hello")
    assert res_none is None
    assert sess.state == ConversationState.IDLE

    # Tracking unknown order ID
    sess_tr = sm.get_or_create_session("sess-tr-unknown")
    sess_tr.state = ConversationState.TRACKING_AWAIT_ORDER_ID
    res_unk = wh.handle_active_state(sess_tr, "NC9999")
    assert "was not found in our demonstration database" in res_unk["reply"]

    # Return flow branches:
    # 1. Unknown order ID
    sess_ret = sm.get_or_create_session("sess-ret-unk")
    sess_ret.state = ConversationState.RETURN_AWAIT_ORDER_ID
    res_ret_unk = wh.handle_active_state(sess_ret, "NC9999")
    assert "was not found in our demonstration records" in res_ret_unk["reply"]

    # 2. Cancelled order cannot be returned
    sess_ret2 = sm.get_or_create_session("sess-ret-cancel")
    sess_ret2.state = ConversationState.RETURN_AWAIT_ORDER_ID
    res_ret_can = wh.handle_active_state(sess_ret2, "NC1004")
    assert "marked as Cancelled" in res_ret_can["reply"]

    # 3. Processing order cannot be returned yet
    sess_ret3 = sm.get_or_create_session("sess-ret-proc")
    sess_ret3.state = ConversationState.RETURN_AWAIT_ORDER_ID
    res_ret_proc = wh.handle_active_state(sess_ret3, "NC1001")
    assert "Processing" in res_ret_proc["reply"]
    assert "cancel this order instead" in res_ret_proc["reply"]

    # 4. Shipped order cannot be returned yet
    sess_ret4 = sm.get_or_create_session("sess-ret-ship")
    sess_ret4.state = ConversationState.RETURN_AWAIT_ORDER_ID
    res_ret_ship = wh.handle_active_state(sess_ret4, "NC1002")
    assert "Shipped" in res_ret_ship["reply"]

    # 5. Out-of-window order (NC1005)
    sess_ret5 = sm.get_or_create_session("sess-ret-out")
    sess_ret5.state = ConversationState.RETURN_AWAIT_ORDER_ID
    res_ret_out = wh.handle_active_state(sess_ret5, "NC1005")
    assert "outside our standard return window" in res_ret_out["reply"]

    # 6. Invalid order ID format during return step
    sess_ret6 = sm.get_or_create_session("sess-ret-bad")
    sess_ret6.state = ConversationState.RETURN_AWAIT_ORDER_ID
    res_ret_bad = wh.handle_active_state(sess_ret6, "not an id")
    assert "Please enter a valid order ID" in res_ret_bad["reply"]

    # 7. Short return reason (< 3 chars)
    sess_ret7 = sm.get_or_create_session("sess-ret-short")
    sess_ret7.state = ConversationState.RETURN_AWAIT_REASON
    sess_ret7.data["order_id"] = "NC1003"
    res_ret_short = wh.handle_active_state(sess_ret7, "no")
    assert "describe the reason for your return" in res_ret_short["reply"]

    # Cancel flow branches:
    # 1. Invalid ID input in cancel step
    sess_can = sm.get_or_create_session("sess-can-bad")
    sess_can.state = ConversationState.CANCEL_AWAIT_ORDER_ID
    res_can_bad = wh.handle_active_state(sess_can, "not an id")
    assert "Please enter a valid order ID formatted like NC1001" in res_can_bad["reply"]

    # 2. Unknown order in cancel step
    sess_can2 = sm.get_or_create_session("sess-can-unk")
    sess_can2.state = ConversationState.CANCEL_AWAIT_ORDER_ID
    res_can_unk = wh.handle_active_state(sess_can2, "NC9999")
    assert "was not found in our demonstration database" in res_can_unk["reply"]

    # 3. Already cancelled order
    sess_can3 = sm.get_or_create_session("sess-can-already")
    sess_can3.state = ConversationState.CANCEL_AWAIT_ORDER_ID
    res_can_already = wh.handle_active_state(sess_can3, "NC1004")
    assert "already cancelled in our system" in res_can_already["reply"]


def test_ticket_repository_remaining_validations(ticket_repository: TicketRepository):
    """Test length boundary conditions in TicketRepository."""
    # Long customer name (> 100)
    with pytest.raises(TicketCreateError, match="between 2 and 100"):
        ticket_repository.create_ticket("A" * 105, "a@b.com", "General Inquiry", "Subject", "Message text")

    # Long subject (> 200)
    with pytest.raises(TicketCreateError, match="between 3 and 200"):
        ticket_repository.create_ticket("Alice", "a@b.com", "General Inquiry", "S" * 205, "Message text")

    # Long message (> 3000)
    with pytest.raises(TicketCreateError, match="between 5 and 3000"):
        ticket_repository.create_ticket("Alice", "a@b.com", "General Inquiry", "Valid Subject", "M" * 3005)


def test_database_safe_close():
    """close_db should handle None gracefully."""
    close_db(None)


def test_compute_data_hash():
    """compute_data_hash produces a deterministic 64-char sha256."""
    h1 = compute_data_hash({"b": 2, "a": 1})
    h2 = compute_data_hash({"a": 1, "b": 2})
    assert h1 == h2
    assert len(h1) == 64


def test_state_manager_expiration_cleanup():
    """StateManager cleans up sessions exceeding TTL."""
    sm = StateManager(ttl_seconds=1)
    sess = sm.get_or_create_session("short-lived")
    # artificially age session
    sess.last_activity = 0.0
    # Next get_or_create should trigger cleanup
    _sess2 = sm.get_or_create_session("new-session")
    assert "short-lived" not in sm._sessions
    assert "new-session" in sm._sessions


def test_api_chat_empty_and_oversized_via_endpoint(client):
    """Test empty string and oversized string through /api/chat endpoint."""
    r_empty = client.post("/api/chat", json={"message": "", "session_id": "api-empty"})
    assert r_empty.status_code == 200
    assert r_empty.get_json()["intent"] == "empty_input"

    r_over = client.post("/api/chat", json={"message": "x" * 1200, "session_id": "api-over"})
    assert r_over.status_code == 200
    assert r_over.get_json()["intent"] == "oversized_input"
