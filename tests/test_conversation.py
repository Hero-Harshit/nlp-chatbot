"""Comprehensive tests for conversation engine, multi-turn states, and workflows."""

from support_sphere.config import Config
from support_sphere.conversation.conversation_engine import ConversationEngine
from support_sphere.conversation.order_service import OrderService
from support_sphere.conversation.state_manager import ConversationState, StateManager
from support_sphere.nlp.classifier import IntentClassifier
from support_sphere.persistence.ticket_repository import TicketRepository


def test_order_service_extraction_and_lookup(order_service: OrderService):
    """Verify regex extraction of order IDs and demo order lookups."""
    assert order_service.extract_order_id("Can you check order NC1001?") == "NC1001"
    assert order_service.extract_order_id("status of nc1002 please") == "NC1002"
    assert order_service.extract_order_id("no order here") is None

    order = order_service.get_order("NC1001")
    assert order is not None
    assert order["status"] == "Processing"
    assert "Alex Mercer" in order["customer_name"]

    summary = order_service.format_order_summary(order)
    assert "Demonstration Order Record: NC1001" in summary
    assert "Processing" in summary


def test_state_manager_session_isolation(state_manager: StateManager):
    """Ensure two separate client sessions maintain completely isolated states."""
    sess1 = state_manager.get_or_create_session("client-1")
    sess2 = state_manager.get_or_create_session("client-2")

    state_manager.set_state("client-1", ConversationState.TRACKING_AWAIT_ORDER_ID, {"order_id": "NC1001"})

    assert sess1.state == ConversationState.TRACKING_AWAIT_ORDER_ID
    assert sess1.data["order_id"] == "NC1001"

    # Client 2 should remain IDLE and unaffected
    assert sess2.state == ConversationState.IDLE
    assert "order_id" not in sess2.data

    # Reset client 1
    state_manager.reset_session("client-1")
    assert sess1.state == ConversationState.IDLE
    assert len(sess1.data) == 0


def test_empty_and_oversized_messages(
    trained_classifier: IntentClassifier,
    state_manager: StateManager,
    order_service: OrderService,
    ticket_repository: TicketRepository,
):
    """Check handling of empty and overly long messages."""
    engine = ConversationEngine(
        classifier=trained_classifier,
        state_manager=state_manager,
        order_service=order_service,
        ticket_repository=ticket_repository,
        intents_path=Config.INTENTS_DATA_PATH,
        policies_path=Config.POLICIES_PATH,
        max_message_length=50,
    )

    # Empty
    res_empty = engine.process_message("test-sess", "")
    assert res_empty["intent"] == "empty_input"
    assert "Please type a message" in res_empty["reply"]

    # Oversized
    res_over = engine.process_message("test-sess", "A" * 60)
    assert res_over["intent"] == "oversized_input"
    assert "exceeds the allowed maximum length" in res_over["reply"]


def test_greetings_and_faq_intents(
    trained_classifier: IntentClassifier,
    state_manager: StateManager,
    order_service: OrderService,
    ticket_repository: TicketRepository,
):
    """Verify standard FAQ questions receive appropriate answers."""
    engine = ConversationEngine(
        classifier=trained_classifier,
        state_manager=state_manager,
        order_service=order_service,
        ticket_repository=ticket_repository,
        intents_path=Config.INTENTS_DATA_PATH,
        policies_path=Config.POLICIES_PATH,
    )

    # Greeting
    res_greet = engine.process_message("sess-faq", "Hello there!")
    assert res_greet["intent"] == "greeting"
    assert "NovaCart" in res_greet["reply"]

    # Shipping Charges
    res_ship = engine.process_message("sess-faq", "What are the shipping charges?")
    assert res_ship["intent"] == "shipping_charges"
    assert "$4.99" in res_ship["reply"]

    # Business Hours
    res_hours = engine.process_message("sess-faq", "What are your business hours?")
    assert res_hours["intent"] == "business_hours"
    assert "9:00 AM" in res_hours["reply"]


def test_order_tracking_workflow(
    trained_classifier: IntentClassifier,
    state_manager: StateManager,
    order_service: OrderService,
    ticket_repository: TicketRepository,
):
    """Verify multi-step order tracking from prompt to lookup."""
    engine = ConversationEngine(
        classifier=trained_classifier,
        state_manager=state_manager,
        order_service=order_service,
        ticket_repository=ticket_repository,
        intents_path=Config.INTENTS_DATA_PATH,
        policies_path=Config.POLICIES_PATH,
    )
    sid = "sess-track-1"

    # Step 1: User asks where their order is without specifying ID
    res1 = engine.process_message(sid, "Where is my order?")
    assert "Please enter your order ID" in res1["reply"]
    sess = state_manager.get_or_create_session(sid)
    assert sess.state == ConversationState.TRACKING_AWAIT_ORDER_ID

    # Step 2: Invalid ID input
    res2 = engine.process_message(sid, "invalid_id")
    assert "Please provide a valid demonstration order ID" in res2["reply"]
    assert sess.state == ConversationState.TRACKING_AWAIT_ORDER_ID

    # Step 3: Valid ID input
    res3 = engine.process_message(sid, "NC1002")
    assert "Demonstration Order Record: NC1002" in res3["reply"]
    assert "Shipped" in res3["reply"]
    assert sess.state == ConversationState.IDLE


def test_order_tracking_immediate_id(
    trained_classifier: IntentClassifier,
    state_manager: StateManager,
    order_service: OrderService,
    ticket_repository: TicketRepository,
):
    """If user supplies order ID immediately in query, lookup directly."""
    engine = ConversationEngine(
        classifier=trained_classifier,
        state_manager=state_manager,
        order_service=order_service,
        ticket_repository=ticket_repository,
        intents_path=Config.INTENTS_DATA_PATH,
        policies_path=Config.POLICIES_PATH,
    )
    res = engine.process_message("sess-track-2", "Track my order NC1001 please")
    assert "Demonstration Order Record: NC1001" in res["reply"]
    assert "Processing" in res["reply"]


def test_workflow_cancellation(
    trained_classifier: IntentClassifier,
    state_manager: StateManager,
    order_service: OrderService,
    ticket_repository: TicketRepository,
):
    """User typing 'cancel' or 'exit' aborts an in-progress workflow."""
    engine = ConversationEngine(
        classifier=trained_classifier,
        state_manager=state_manager,
        order_service=order_service,
        ticket_repository=ticket_repository,
        intents_path=Config.INTENTS_DATA_PATH,
        policies_path=Config.POLICIES_PATH,
    )
    sid = "sess-abort"

    engine.process_message(sid, "Where is my order?")
    sess = state_manager.get_or_create_session(sid)
    assert sess.state == ConversationState.TRACKING_AWAIT_ORDER_ID

    res_cancel = engine.process_message(sid, "cancel")
    assert "Workflow cancelled" in res_cancel["reply"]
    assert sess.state == ConversationState.IDLE


def test_return_request_workflow_complete(
    trained_classifier: IntentClassifier,
    state_manager: StateManager,
    order_service: OrderService,
    ticket_repository: TicketRepository,
):
    """Verify return workflow: prompt -> order validation -> reason -> ticket creation."""
    engine = ConversationEngine(
        classifier=trained_classifier,
        state_manager=state_manager,
        order_service=order_service,
        ticket_repository=ticket_repository,
        intents_path=Config.INTENTS_DATA_PATH,
        policies_path=Config.POLICIES_PATH,
    )
    sid = "sess-return"

    # Step 1: Start return
    res1 = engine.process_message(sid, "I want to start a return")
    assert "provide your Order ID" in res1["reply"]

    # Step 2: Provide eligible delivered order NC1003
    res2 = engine.process_message(sid, "NC1003")
    assert "eligible for return" in res2["reply"]
    assert "What is the reason" in res2["reply"]

    # Step 3: Provide reason
    res3 = engine.process_message(sid, "The keyboard keys are sticking and defective.")
    assert "✅ Return request recorded!" in res3["reply"]
    assert "Ticket Reference: TCK-" in res3["reply"]
    assert "Order Reference: NC1003" in res3["reply"]

    sess = state_manager.get_or_create_session(sid)
    assert sess.state == ConversationState.IDLE


def test_cancellation_workflow(
    trained_classifier: IntentClassifier,
    state_manager: StateManager,
    order_service: OrderService,
    ticket_repository: TicketRepository,
):
    """Verify cancellation flow for Processing vs Shipped orders."""
    engine = ConversationEngine(
        classifier=trained_classifier,
        state_manager=state_manager,
        order_service=order_service,
        ticket_repository=ticket_repository,
        intents_path=Config.INTENTS_DATA_PATH,
        policies_path=Config.POLICIES_PATH,
    )
    sid = "sess-cancel"

    # Processing order (NC1001) cancellation
    engine.process_message(sid, "I want to cancel my order")
    res_cancel_proc = engine.process_message(sid, "NC1001")
    assert "Cancellation request ticket created" in res_cancel_proc["reply"]
    assert "Status: Processing" in res_cancel_proc["reply"]

    # Shipped order (NC1002) cancellation rejected
    engine.process_message(sid, "I want to cancel my order")
    res_cancel_ship = engine.process_message(sid, "NC1002")
    assert "already been shipped" in res_cancel_ship["reply"]


def test_human_escalation_intent(
    trained_classifier: IntentClassifier,
    state_manager: StateManager,
    order_service: OrderService,
    ticket_repository: TicketRepository,
):
    """Requesting a human agent triggers escalation and ticket action."""
    engine = ConversationEngine(
        classifier=trained_classifier,
        state_manager=state_manager,
        order_service=order_service,
        ticket_repository=ticket_repository,
        intents_path=Config.INTENTS_DATA_PATH,
        policies_path=Config.POLICIES_PATH,
    )
    res = engine.process_message("sess-esc", "I want to talk to a real person please")
    assert res["intent"] == "contact_human"
    assert res["action"] == "open_ticket_modal"
    assert "support ticket" in res["reply"]


def test_unsupported_out_of_scope_fallback(
    trained_classifier: IntentClassifier,
    state_manager: StateManager,
    order_service: OrderService,
    ticket_repository: TicketRepository,
):
    """Nonsense or completely out-of-scope query triggers honest fallback."""
    engine = ConversationEngine(
        classifier=trained_classifier,
        state_manager=state_manager,
        order_service=order_service,
        ticket_repository=ticket_repository,
        intents_path=Config.INTENTS_DATA_PATH,
        policies_path=Config.POLICIES_PATH,
    )
    res = engine.process_message("sess-fall", "Can you write a python script for quantum teleportation?")
    assert res["intent"] == "fallback_unsupported"
    assert "not completely certain I understood" in res["reply"]
    assert len(res["suggested_replies"]) > 0
