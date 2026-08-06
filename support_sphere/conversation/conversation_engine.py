"""Central conversation engine orchestrating NLP, multi-turn states, and business logic."""

import json
import logging
import random
from pathlib import Path
from typing import Any

from support_sphere.conversation.order_service import OrderService
from support_sphere.conversation.state_manager import StateManager
from support_sphere.conversation.workflows import WorkflowHandler
from support_sphere.nlp.classifier import IntentClassifier
from support_sphere.persistence.ticket_repository import TicketRepository

logger = logging.getLogger(__name__)

DEFAULT_STARTER_SUGGESTIONS = [
    "Where is my order?",
    "What is your return policy?",
    "How long does delivery take?",
    "What payment methods are accepted?",
    "I want to cancel my order",
    "I need to contact customer support",
]

INTENT_SUGGESTIONS_MAP: dict[str, list[str]] = {
    "greeting": [
        "Where is my order?",
        "What is your return policy?",
        "How long does delivery take?",
        "What payment methods are accepted?",
    ],
    "general_assistance": [
        "Where is my order?",
        "What is your return policy?",
        "How much is shipping?",
        "I need to contact customer support",
    ],
    "shipping_delivery_times": [
        "How much is shipping?",
        "Where is my order?",
        "What is your return policy?",
    ],
    "shipping_charges": [
        "How long does delivery take?",
        "What payment methods are accepted?",
        "Where is my order?",
    ],
    "return_policy": [
        "Start a return",
        "What is your refund policy?",
        "I want to cancel my order",
    ],
    "refund_policy": [
        "What is your return policy?",
        "Where is my order?",
        "I need to contact customer support",
    ],
    "payment_methods": [
        "How much is shipping?",
        "What is your return policy?",
        "Do you have a warranty?",
    ],
    "product_information": [
        "What is your return policy?",
        "How long does delivery take?",
        "What payment methods are accepted?",
    ],
    "account_login": [
        "I need to contact customer support",
        "Where is my order?",
    ],
    "business_hours": [
        "I need to contact customer support",
        "Where is my order?",
    ],
    "thank_you": [
        "Where is my order?",
        "What is your return policy?",
        "Goodbye",
    ],
    "goodbye": [
        "Hello",
        "Where is my order?",
    ],
}


class ConversationEngine:
    """Coordinates intent classification, conversation state, workflows, and responses."""

    def __init__(
        self,
        classifier: IntentClassifier,
        state_manager: StateManager,
        order_service: OrderService,
        ticket_repository: TicketRepository,
        intents_path: Path | str,
        policies_path: Path | str,
        max_message_length: int = 1000,
    ):
        self.classifier = classifier
        self.state_manager = state_manager
        self.order_service = order_service
        self.ticket_repo = ticket_repository
        self.workflow_handler = WorkflowHandler(order_service, ticket_repository)
        self.max_message_length = max_message_length

        self.intents_responses: dict[str, list[str]] = {}
        self.load_intents_responses(intents_path)

        self.policies: dict[str, Any] = {}
        self.load_policies(policies_path)

    def load_intents_responses(self, intents_path: Path | str) -> None:
        """Cache canned responses for each intent from intents.json."""
        path = Path(intents_path)
        if not path.is_file():
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                for item in data.get("intents", []):
                    self.intents_responses[item["tag"]] = item.get("responses", [])
        except (json.JSONDecodeError, OSError) as err:
            logger.error("Failed to load intent responses: %s", err)

    def load_policies(self, policies_path: Path | str) -> None:
        """Load business policies."""
        path = Path(policies_path)
        if not path.is_file():
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                self.policies = json.load(f)
        except (json.JSONDecodeError, OSError) as err:
            logger.error("Failed to load policies: %s", err)

    def process_message(
        self,
        session_id: str | None,
        user_message: str | None,
    ) -> dict[str, Any]:
        """Main entry point to process a chat message and generate a structured reply."""
        session = self.state_manager.get_or_create_session(session_id)
        effective_session_id = session.session_id

        # 1. Validate input text
        if user_message is None or not isinstance(user_message, str) or not user_message.strip():
            return {
                "reply": "Please type a message or select one of the suggested questions below.",
                "intent": "empty_input",
                "confidence": 0.0,
                "action": None,
                "suggested_replies": DEFAULT_STARTER_SUGGESTIONS[:4],
                "session_id": effective_session_id,
            }

        raw_message = user_message.strip()

        # 2. Check maximum input length limit
        if len(raw_message) > self.max_message_length:
            return {
                "reply": (
                    f"Your message exceeds the allowed maximum length of {self.max_message_length} characters. "
                    "Please provide a shorter message so I can assist you effectively."
                ),
                "intent": "oversized_input",
                "confidence": 0.0,
                "action": None,
                "suggested_replies": DEFAULT_STARTER_SUGGESTIONS[:4],
                "session_id": effective_session_id,
            }

        # 3. Check if session has an active multi-turn workflow
        active_result = self.workflow_handler.handle_active_state(session, raw_message)
        if active_result is not None:
            active_result["session_id"] = effective_session_id
            return active_result

        # 4. Predict intent using NLP classifier
        prediction = self.classifier.predict(raw_message)
        logger.info(
            "Session %s: predicted intent='%s', confidence=%.3f, is_confident=%s",
            effective_session_id[:8],
            prediction.intent,
            prediction.confidence,
            prediction.is_confident,
        )

        # 5. Handle low confidence or unsupported questions
        if (
            not prediction.is_confident
            or prediction.intent == "unsupported_out_of_scope"
            or prediction.intent == IntentClassifier.FALLBACK_INTENT
        ):
            return {
                "reply": (
                    "I am not completely certain I understood your request. "
                    "I am specialized in NovaCart customer support topics such as order tracking, "
                    "shipping policies, returns, refunds, order cancellations, and submitting support tickets.\n\n"
                    "Could you rephrase your question, or pick from the suggested options below?"
                ),
                "intent": "fallback_unsupported",
                "confidence": round(prediction.confidence, 4),
                "action": None,
                "suggested_replies": DEFAULT_STARTER_SUGGESTIONS,
                "session_id": effective_session_id,
            }

        # 6. Route high-confidence intent
        tag = prediction.intent

        # Order Tracking workflow trigger
        if tag == "order_tracking":
            result = self.workflow_handler.start_order_tracking(session, raw_message)
            result["confidence"] = round(prediction.confidence, 4)
            result["session_id"] = effective_session_id
            return result

        # Return Policy & Return Request trigger
        if tag == "return_policy":
            # Check if user specifically asks to initiate/start a return
            msg_lower = raw_message.lower()
            if any(k in msg_lower for k in ("initiate", "start", "make a return", "send back", "return my", "return order")):
                result = self.workflow_handler.start_return_request(session, raw_message)
                result["confidence"] = round(prediction.confidence, 4)
                result["session_id"] = effective_session_id
                return result
            # Otherwise deliver standard policy answer with return action prompt
            replies = self.intents_responses.get(tag, [])
            reply_text = replies[0] if replies else "NovaCart allows returns within 30 days of delivery."
            return {
                "reply": reply_text,
                "intent": tag,
                "confidence": round(prediction.confidence, 4),
                "action": None,
                "suggested_replies": ["Start a return", "What is your refund policy?", "Where is my order?"],
                "session_id": effective_session_id,
            }

        # Order Cancellation trigger
        if tag == "order_cancellation":
            result = self.workflow_handler.start_cancellation_request(session, raw_message)
            result["confidence"] = round(prediction.confidence, 4)
            result["session_id"] = effective_session_id
            return result

        # Human Escalation trigger
        if tag == "contact_human":
            result = self.workflow_handler.handle_human_escalation(session)
            result["confidence"] = round(prediction.confidence, 4)
            result["session_id"] = effective_session_id
            return result

        # Standard FAQ intents
        responses = self.intents_responses.get(tag, [])
        if responses:
            chosen_reply = responses[0] if len(responses) == 1 else random.choice(responses)
        else:
            chosen_reply = "I understand your request. How else can I help you with NovaCart?"

        suggestions = INTENT_SUGGESTIONS_MAP.get(tag, DEFAULT_STARTER_SUGGESTIONS[:3])

        return {
            "reply": chosen_reply,
            "intent": tag,
            "confidence": round(prediction.confidence, 4),
            "action": None,
            "suggested_replies": suggestions,
            "session_id": effective_session_id,
        }
