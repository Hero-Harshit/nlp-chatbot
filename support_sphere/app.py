"""Flask web server, REST API endpoints, and application factory."""

import logging
import sqlite3
import sys
from pathlib import Path
from typing import Any

from flask import Flask, Response, jsonify, render_template, request

# Ensure stdout/stderr handle Unicode paths gracefully on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Ensure package root directory is present in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from support_sphere.config import Config, get_config
from support_sphere.conversation.conversation_engine import (
    DEFAULT_STARTER_SUGGESTIONS,
    ConversationEngine,
)
from support_sphere.conversation.order_service import OrderService
from support_sphere.conversation.state_manager import StateManager
from support_sphere.nlp.dataset_loader import compute_file_hash
from support_sphere.nlp.model_registry import ModelRegistry
from support_sphere.persistence.db import init_db
from support_sphere.persistence.ticket_repository import (
    TicketCreateError,
    TicketRepository,
)

logger = logging.getLogger(__name__)


def create_app(config_class: type[Config] | None = None) -> Flask:
    """Application factory for SupportSphere AI."""
    app = Flask(
        __name__,
        template_folder=str(Path(__file__).resolve().parent / "templates"),
        static_folder=str(Path(__file__).resolve().parent / "static"),
    )

    if config_class is None:
        config_class = get_config()
    app.config.from_object(config_class)

    # Initialize SQLite database
    init_db(app.config["DATABASE_PATH"])

    # Load or train the NLP Intent Classifier
    classifier = ModelRegistry.load_or_train(
        dataset_path=app.config["INTENTS_DATA_PATH"],
        model_path=app.config["MODEL_FILE"],
        metadata_path=app.config["MODEL_METADATA_FILE"],
        confidence_threshold=app.config["CONFIDENCE_THRESHOLD"],
    )

    # Instantiate services
    state_manager = StateManager()
    order_service = OrderService(app.config["DEMO_ORDERS_PATH"])
    ticket_repo = TicketRepository(app.config["DATABASE_PATH"])

    conversation_engine = ConversationEngine(
        classifier=classifier,
        state_manager=state_manager,
        order_service=order_service,
        ticket_repository=ticket_repo,
        intents_path=app.config["INTENTS_DATA_PATH"],
        policies_path=app.config["POLICIES_PATH"],
        max_message_length=app.config["MAX_MESSAGE_LENGTH"],
    )

    # Store references on app context
    app.classifier = classifier
    app.state_manager = state_manager
    app.order_service = order_service
    app.ticket_repo = ticket_repo
    app.conversation_engine = conversation_engine

    # --- SECURITY HEADERS ---
    @app.after_request
    def set_security_headers(response: Response) -> Response:
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
            "font-src 'self' https://fonts.gstatic.com; "
            "img-src 'self' data:; "
            "script-src 'self';"
        )
        return response

    # --- ERROR HANDLERS ---
    @app.errorhandler(400)
    def handle_bad_request(err: Any) -> tuple[Response, int]:
        return jsonify({"error": "Bad request", "message": str(err)}), 400

    @app.errorhandler(404)
    def handle_not_found(err: Any) -> tuple[Response, int]:
        return jsonify({"error": "Resource not found"}), 404

    @app.errorhandler(413)
    def handle_payload_too_large(err: Any) -> tuple[Response, int]:
        return jsonify({"error": "Payload too large. Message exceeds allowed limit."}), 413

    @app.errorhandler(500)
    def handle_server_error(err: Any) -> tuple[Response, int]:
        logger.error("Unhandled internal error: %s", err)
        return (
            jsonify({
                "error": "Internal server error",
                "message": "An error occurred while processing your request. Please try again.",
            }),
            500,
        )

    # --- ROUTES ---

    @app.route("/")
    def index() -> str:
        """Render customer support web interface."""
        return render_template(
            "index.html",
            store_name=app.config["DEMO_COMPANY_NAME"],
            starter_questions=DEFAULT_STARTER_SUGGESTIONS,
            confidence_threshold=app.config["CONFIDENCE_THRESHOLD"],
        )

    @app.route("/api/chat", methods=["POST"])
    def chat_endpoint() -> tuple[Response, int]:
        """Process incoming chat message and return structured response."""
        if not request.is_json:
            return jsonify({"error": "Request must contain JSON payload (application/json)."}), 400

        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "Invalid JSON object provided."}), 400

        user_message = data.get("message")
        session_id = data.get("session_id")

        if user_message is None:
            return jsonify({"error": "Missing required 'message' field."}), 400

        if not isinstance(user_message, str):
            return jsonify({"error": "'message' field must be a string."}), 400

        result = app.conversation_engine.process_message(
            session_id=session_id,
            user_message=user_message,
        )
        return jsonify(result), 200

    @app.route("/api/chat/reset", methods=["POST"])
    def chat_reset() -> tuple[Response, int]:
        """Reset conversation session state."""
        data = request.get_json(silent=True) or {}
        session_id = data.get("session_id")
        if session_id:
            app.state_manager.reset_session(session_id)
        return jsonify({"status": "success", "message": "Conversation session reset."}), 200

    @app.route("/api/tickets", methods=["POST"])
    def tickets_endpoint() -> tuple[Response, int]:
        """Validate and persist support tickets into local SQLite."""
        if not request.is_json:
            return jsonify({"error": "Request must contain JSON payload."}), 400

        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "Invalid JSON payload."}), 400

        customer_name = data.get("customer_name")
        email = data.get("email")
        category = data.get("category")
        subject = data.get("subject")
        message = data.get("message")
        order_reference = data.get("order_reference")
        demo_ack = data.get("demo_disclaimer_accepted")

        # Explicit acknowledgment required
        if not demo_ack:
            return (
                jsonify({
                    "error": "Validation Error",
                    "message": "You must acknowledge that this is demonstration data stored locally.",
                }),
                400,
            )

        try:
            created_ticket = app.ticket_repo.create_ticket(
                customer_name=customer_name,
                email=email,
                category=category,
                subject=subject,
                message=message,
                order_reference=order_reference,
            )
            return (
                jsonify({
                    "status": "success",
                    "ticket": created_ticket,
                    "notice": (
                        "Ticket stored in local demonstration database. "
                        "This demo does not contact real external personnel."
                    ),
                }),
                201,
            )
        except TicketCreateError as val_err:
            return jsonify({"error": "Validation Error", "message": str(val_err)}), 400
        except (sqlite3.Error, OSError) as db_err:
            logger.error("Ticket persistence failure: %s", db_err)
            return (
                jsonify({
                    "error": "Storage Failure",
                    "message": "Unable to save support ticket at this time. Please try again later.",
                }),
                500,
            )

    @app.route("/api/health", methods=["GET"])
    def health_endpoint() -> tuple[Response, int]:
        """Application health check endpoint."""
        model_ready = getattr(app.classifier, "is_trained", False)
        try:
            dataset_hash = compute_file_hash(app.config["INTENTS_DATA_PATH"])
            dataset_ok = bool(dataset_hash)
        except (OSError, FileNotFoundError):
            dataset_ok = False

        db_path = Path(app.config["DATABASE_PATH"])
        db_exists = db_path.is_file()

        return (
            jsonify({
                "status": "healthy" if (model_ready and dataset_ok) else "degraded",
                "service": "SupportSphere AI",
                "company": app.config["DEMO_COMPANY_NAME"],
                "model_trained": model_ready,
                "dataset_valid": dataset_ok,
                "database_ready": db_exists,
                "version": "1.0.0",
            }),
            200,
        )

    @app.route("/api/orders/demo", methods=["GET"])
    def demo_orders_endpoint() -> tuple[Response, int]:
        """Return list of sample demo orders for evaluation reference."""
        return (
            jsonify({
                "_notice": "Fictional demonstration orders for testing.",
                "orders": list(app.order_service.orders.values()),
            }),
            200,
        )

    return app


if __name__ == "__main__":
    application = create_app()
    application.run(host="127.0.0.1", port=5000, debug=True)
