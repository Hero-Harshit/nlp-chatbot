"""Multi-turn workflow handlers for orders, returns, cancellations, and escalation."""

import re
from typing import Any

from support_sphere.conversation.order_service import OrderService
from support_sphere.conversation.state_manager import (
    ConversationState,
    SessionContext,
)
from support_sphere.persistence.ticket_repository import TicketRepository

EXIT_COMMANDS = {"cancel", "exit", "stop", "back", "nevermind", "quit", "abort"}


def is_exit_command(text: str) -> bool:
    """Check if user entered a command to abort current multi-turn workflow."""
    if not text:
        return False
    clean = re.sub(r"[^\w\s]", "", text.strip().lower())
    return clean in EXIT_COMMANDS


class WorkflowHandler:
    """Dispatches and manages interactive multi-turn workflows."""

    def __init__(
        self,
        order_service: OrderService,
        ticket_repository: TicketRepository,
    ):
        self.order_service = order_service
        self.ticket_repo = ticket_repository

    def handle_active_state(
        self,
        session: SessionContext,
        user_message: str,
    ) -> dict[str, Any] | None:
        """Handle incoming message if the session is in a non-IDLE state.

        Returns None if session is IDLE.
        """
        if session.state == ConversationState.IDLE:
            return None

        # Check for user abort command
        if is_exit_command(user_message):
            session.reset()
            return {
                "reply": "Workflow cancelled. How else can I assist you with NovaCart today?",
                "intent": "workflow_cancelled",
                "confidence": 1.0,
                "action": None,
                "suggested_replies": [
                    "Where is my order?",
                    "What is your return policy?",
                    "How long does delivery take?",
                ],
            }

        # Dispatch based on current state
        if session.state == ConversationState.TRACKING_AWAIT_ORDER_ID:
            return self._step_tracking_lookup(session, user_message)

        if session.state == ConversationState.RETURN_AWAIT_ORDER_ID:
            return self._step_return_check_order(session, user_message)

        if session.state == ConversationState.RETURN_AWAIT_REASON:
            return self._step_return_record_reason(session, user_message)

        if session.state == ConversationState.CANCEL_AWAIT_ORDER_ID:
            return self._step_cancel_check_order(session, user_message)

        # Fallback reset if state is unrecognized
        session.reset()
        return None

    # --- ORDER TRACKING WORKFLOW ---

    def start_order_tracking(
        self,
        session: SessionContext,
        user_message: str,
    ) -> dict[str, Any]:
        """Initiate order tracking workflow or immediately fulfill if ID is provided."""
        extracted_id = self.order_service.extract_order_id(user_message)
        if extracted_id:
            # Immediate resolution
            return self._resolve_order_tracking(session, extracted_id)

        session.state = ConversationState.TRACKING_AWAIT_ORDER_ID
        return {
            "reply": (
                "I can check the status of any demonstration order. "
                "Please enter your order ID (such as NC1001, NC1002, or NC1003). "
                "You can type 'cancel' to exit."
            ),
            "intent": "order_tracking",
            "confidence": 1.0,
            "action": None,
            "suggested_replies": ["NC1001", "NC1002", "NC1003", "Cancel"],
        }

    def _step_tracking_lookup(
        self,
        session: SessionContext,
        user_message: str,
    ) -> dict[str, Any]:
        extracted_id = self.order_service.extract_order_id(user_message)
        if not extracted_id:
            return {
                "reply": (
                    "Please provide a valid demonstration order ID formatted like 'NC1001' "
                    "(e.g., NC1001, NC1002, NC1003), or type 'cancel' to exit."
                ),
                "intent": "order_tracking",
                "confidence": 0.9,
                "action": None,
                "suggested_replies": ["NC1001", "NC1002", "Cancel"],
            }
        return self._resolve_order_tracking(session, extracted_id)

    def _resolve_order_tracking(
        self,
        session: SessionContext,
        order_id: str,
    ) -> dict[str, Any]:
        order = self.order_service.get_order(order_id)
        session.reset()

        if not order:
            return {
                "reply": (
                    f"Order '{order_id}' was not found in our demonstration database.\n"
                    "Available demo IDs to try: NC1001 (Processing), NC1002 (Shipped), "
                    "NC1003 (Delivered), NC1004 (Cancelled)."
                ),
                "intent": "order_tracking",
                "confidence": 1.0,
                "action": None,
                "suggested_replies": ["NC1001", "NC1002", "NC1003"],
            }

        summary = self.order_service.format_order_summary(order)
        return {
            "reply": summary,
            "intent": "order_tracking",
            "confidence": 1.0,
            "action": None,
            "suggested_replies": [
                "What is your return policy?",
                "I need to contact customer support",
            ],
        }

    # --- RETURN REQUEST WORKFLOW ---

    def start_return_request(
        self,
        session: SessionContext,
        user_message: str,
    ) -> dict[str, Any]:
        """Initiate return request workflow."""
        extracted_id = self.order_service.extract_order_id(user_message)
        if extracted_id:
            return self._verify_order_for_return(session, extracted_id)

        session.state = ConversationState.RETURN_AWAIT_ORDER_ID
        return {
            "reply": (
                "NovaCart accepts returns within 30 days of delivery for unused items. "
                "To initiate a demonstration return request, please provide your Order ID "
                "(e.g., NC1003). You can type 'cancel' to exit."
            ),
            "intent": "return_policy",
            "confidence": 1.0,
            "action": None,
            "suggested_replies": ["NC1003", "NC1001", "Cancel"],
        }

    def _step_return_check_order(
        self,
        session: SessionContext,
        user_message: str,
    ) -> dict[str, Any]:
        extracted_id = self.order_service.extract_order_id(user_message)
        if not extracted_id:
            return {
                "reply": (
                    "Please enter a valid order ID (e.g. NC1003) to proceed with your return request, "
                    "or type 'cancel' to exit."
                ),
                "intent": "return_policy",
                "confidence": 0.9,
                "action": None,
                "suggested_replies": ["NC1003", "Cancel"],
            }
        return self._verify_order_for_return(session, extracted_id)

    def _verify_order_for_return(
        self,
        session: SessionContext,
        order_id: str,
    ) -> dict[str, Any]:
        order = self.order_service.get_order(order_id)
        if not order:
            session.reset()
            return {
                "reply": (
                    f"Order '{order_id}' was not found in our demonstration records. "
                    "For testing returns, try order NC1003 (Delivered)."
                ),
                "intent": "return_policy",
                "confidence": 1.0,
                "action": None,
                "suggested_replies": ["NC1003", "Where is my order?"],
            }

        status = order.get("status")
        if status == "Cancelled":
            session.reset()
            return {
                "reply": (
                    f"Demonstration order {order_id} has been marked as Cancelled, "
                    "so it is not eligible for a return."
                ),
                "intent": "return_policy",
                "confidence": 1.0,
                "action": None,
                "suggested_replies": ["Where is my order?", "Contact support"],
            }

        if status == "Processing":
            session.reset()
            return {
                "reply": (
                    f"Demonstration order {order_id} is currently 'Processing' and has not been delivered yet. "
                    "Returns can only be requested after delivery. "
                    "Would you like to cancel this order instead?"
                ),
                "intent": "return_policy",
                "confidence": 1.0,
                "action": None,
                "suggested_replies": ["I want to cancel my order", "Where is my order?"],
            }

        if status == "Shipped":
            session.reset()
            return {
                "reply": (
                    f"Demonstration order {order_id} is currently 'Shipped' and in transit. "
                    "Once you receive the package, you can initiate a return within 30 days."
                ),
                "intent": "return_policy",
                "confidence": 1.0,
                "action": None,
                "suggested_replies": ["Where is my order?", "What is your refund policy?"],
            }

        if order_id == "NC1005":
            # Out of window demo case
            session.reset()
            return {
                "reply": (
                    f"Demonstration order {order_id} was delivered over 30 days ago and is outside "
                    "our standard return window. You can open a support ticket if you have special circumstances."
                ),
                "intent": "return_policy",
                "confidence": 1.0,
                "action": "open_ticket_modal",
                "suggested_replies": ["I need to contact customer support"],
            }

        # Order is eligible (e.g. NC1003)
        session.data["order_id"] = order_id
        session.data["customer_name"] = order.get("customer_name", "Demo Customer")
        session.state = ConversationState.RETURN_AWAIT_REASON

        return {
            "reply": (
                f"Demonstration order {order_id} ({order.get('customer_name')}) is eligible for return. "
                "What is the reason for your return request? (e.g., Defective item, Wrong size, Changed mind)"
            ),
            "intent": "return_policy",
            "confidence": 1.0,
            "action": None,
            "suggested_replies": [
                "Defective item",
                "Wrong size",
                "Item not as described",
                "Cancel",
            ],
        }

    def _step_return_record_reason(
        self,
        session: SessionContext,
        user_message: str,
    ) -> dict[str, Any]:
        reason = user_message.strip()
        if len(reason) < 3:
            return {
                "reply": "Please describe the reason for your return in a few words, or type 'cancel' to exit.",
                "intent": "return_policy",
                "confidence": 0.9,
                "action": None,
                "suggested_replies": ["Defective item", "Wrong size", "Cancel"],
            }

        order_id = session.data.get("order_id", "NC1003")
        customer_name = session.data.get("customer_name", "Demo Customer")
        session.reset()

        # Create support ticket for return request
        ticket = self.ticket_repo.create_ticket(
            customer_name=customer_name,
            email="demo-customer@novacart-demo.local",
            category="Return Request",
            subject=f"Return Request for Order {order_id}",
            message=f"Return request initiated by customer for demo order {order_id}. Stated reason: {reason}",
            order_reference=order_id,
        )

        return {
            "reply": (
                f"✅ Return request recorded!\n\n"
                f"• Ticket Reference: {ticket['ticket_id']}\n"
                f"• Order Reference: {order_id}\n"
                f"• Reason: {reason}\n\n"
                f"ℹ️ Notice: This demonstration ticket has been saved to the local SQLite database. "
                f"In a live store, a prepaid return shipping label would be emailed. "
                f"No real package or refund will be dispatched."
            ),
            "intent": "return_policy",
            "confidence": 1.0,
            "action": None,
            "suggested_replies": [
                "What is your refund policy?",
                "Where is my order?",
            ],
        }

    # --- ORDER CANCELLATION WORKFLOW ---

    def start_cancellation_request(
        self,
        session: SessionContext,
        user_message: str,
    ) -> dict[str, Any]:
        """Initiate cancellation workflow."""
        extracted_id = self.order_service.extract_order_id(user_message)
        if extracted_id:
            return self._verify_order_for_cancellation(session, extracted_id)

        session.state = ConversationState.CANCEL_AWAIT_ORDER_ID
        return {
            "reply": (
                "NovaCart allows order cancellations for orders currently in 'Processing' status. "
                "Please enter your demonstration order ID (such as NC1001). "
                "You can type 'cancel' to exit."
            ),
            "intent": "order_cancellation",
            "confidence": 1.0,
            "action": None,
            "suggested_replies": ["NC1001", "NC1002", "Cancel"],
        }

    def _step_cancel_check_order(
        self,
        session: SessionContext,
        user_message: str,
    ) -> dict[str, Any]:
        extracted_id = self.order_service.extract_order_id(user_message)
        if not extracted_id:
            return {
                "reply": (
                    "Please enter a valid order ID formatted like NC1001 to check cancellation eligibility, "
                    "or type 'cancel' to exit."
                ),
                "intent": "order_cancellation",
                "confidence": 0.9,
                "action": None,
                "suggested_replies": ["NC1001", "Cancel"],
            }
        return self._verify_order_for_cancellation(session, extracted_id)

    def _verify_order_for_cancellation(
        self,
        session: SessionContext,
        order_id: str,
    ) -> dict[str, Any]:
        order = self.order_service.get_order(order_id)
        session.reset()

        if not order:
            return {
                "reply": (
                    f"Order '{order_id}' was not found in our demonstration database. "
                    "To test cancellation, try order NC1001 (Processing)."
                ),
                "intent": "order_cancellation",
                "confidence": 1.0,
                "action": None,
                "suggested_replies": ["NC1001", "Where is my order?"],
            }

        status = order.get("status")
        if status == "Cancelled":
            return {
                "reply": (
                    f"Demonstration order {order_id} is already cancelled in our system."
                ),
                "intent": "order_cancellation",
                "confidence": 1.0,
                "action": None,
                "suggested_replies": ["Where is my order?", "Contact support"],
            }

        if status in ("Shipped", "Delivered"):
            return {
                "reply": (
                    f"Demonstration order {order_id} has already been {status.lower()} and cannot be cancelled directly. "
                    "Once delivered, you may initiate a return within 30 days."
                ),
                "intent": "order_cancellation",
                "confidence": 1.0,
                "action": None,
                "suggested_replies": ["What is your return policy?", "Contact support"],
            }

        # Order is Processing (e.g. NC1001) - create cancellation ticket
        customer_name = order.get("customer_name", "Demo Customer")
        ticket = self.ticket_repo.create_ticket(
            customer_name=customer_name,
            email="demo-customer@novacart-demo.local",
            category="Cancellation Request",
            subject=f"Cancellation Request for Order {order_id}",
            message=f"Customer requested cancellation for processing order {order_id}.",
            order_reference=order_id,
        )

        return {
            "reply": (
                f"✅ Cancellation request ticket created!\n\n"
                f"• Ticket Reference: {ticket['ticket_id']}\n"
                f"• Order: {order_id} (Status: Processing)\n\n"
                f"ℹ️ Notice: This ticket is logged in the local demonstration database. "
                f"In our demo policy, processing orders are flagged for cancellation before warehouse fulfillment. "
                f"No real payment or external order is modified."
            ),
            "intent": "order_cancellation",
            "confidence": 1.0,
            "action": None,
            "suggested_replies": [
                "Where is my order?",
                "What is your return policy?",
            ],
        }

    # --- HUMAN ESCALATION ---

    def handle_human_escalation(
        self,
        session: SessionContext,
    ) -> dict[str, Any]:
        """Provide human support escalation information and offer ticket modal."""
        session.reset()
        return {
            "reply": (
                "You can connect with human support at NovaCart through our local ticket system. "
                "Our demonstration support hours are Monday–Friday 9:00 AM – 6:00 PM EST.\n\n"
                "Would you like to submit a support ticket now?"
            ),
            "intent": "contact_human",
            "confidence": 1.0,
            "action": "open_ticket_modal",
            "suggested_replies": [
                "Submit Support Ticket",
                "What are your business hours?",
                "Where is my order?",
            ],
        }
