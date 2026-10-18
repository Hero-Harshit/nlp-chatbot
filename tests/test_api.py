"""Tests for Flask REST API endpoints, response schemas, and HTTP status codes."""

from flask.testing import FlaskClient


def test_index_route(client: FlaskClient):
    """GET / should render the HTML chat interface."""
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"SupportSphere AI" in resp.data
    assert b"NovaCart" in resp.data
    assert resp.headers["Content-Type"].startswith("text/html")
    assert resp.headers.get("X-Content-Type-Options") == "nosniff"


def test_api_health_endpoint(client: FlaskClient):
    """GET /api/health returns application and model readiness."""
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "healthy"
    assert data["model_trained"] is True
    assert data["dataset_valid"] is True


def test_api_demo_orders_endpoint(client: FlaskClient):
    """GET /api/orders/demo returns demonstration orders list."""
    resp = client.get("/api/orders/demo")
    assert resp.status_code == 200
    data = resp.get_json()
    assert "orders" in data
    assert len(data["orders"]) >= 5


def test_api_chat_valid_message(client: FlaskClient):
    """POST /api/chat with valid input returns expected JSON response schema."""
    payload = {"message": "Hello!", "session_id": "test-client-1"}
    resp = client.post("/api/chat", json=payload)
    assert resp.status_code == 200

    data = resp.get_json()
    assert "reply" in data
    assert "intent" in data
    assert "confidence" in data
    assert "suggested_replies" in data
    assert data["intent"] == "greeting"
    assert data["session_id"] == "test-client-1"


def test_api_chat_missing_message(client: FlaskClient):
    """POST /api/chat without 'message' field should return 400 Bad Request."""
    resp = client.post("/api/chat", json={"session_id": "123"})
    assert resp.status_code == 400
    data = resp.get_json()
    assert "Missing required 'message' field" in data["error"]


def test_api_chat_non_string_message(client: FlaskClient):
    """POST /api/chat with non-string message should return 400."""
    resp = client.post("/api/chat", json={"message": 12345})
    assert resp.status_code == 400
    data = resp.get_json()
    assert "'message' field must be a string" in data["error"]


def test_api_chat_non_json_content_type(client: FlaskClient):
    """POST /api/chat without application/json headers must return 400."""
    resp = client.post("/api/chat", data="hello world", content_type="text/plain")
    assert resp.status_code == 400


def test_api_chat_multi_turn_state_progression(client: FlaskClient):
    """POST /api/chat maintains workflow state across multiple HTTP calls."""
    sid = "multi-turn-client"

    # Message 1: Initiate tracking
    r1 = client.post("/api/chat", json={"message": "Where is my order?", "session_id": sid})
    assert r1.status_code == 200
    d1 = r1.get_json()
    assert "Please enter your order ID" in d1["reply"]

    # Message 2: Send order ID
    r2 = client.post("/api/chat", json={"message": "NC1002", "session_id": sid})
    assert r2.status_code == 200
    d2 = r2.get_json()
    assert "Demonstration Order Record: NC1002" in d2["reply"]
    assert "Shipped" in d2["reply"]


def test_api_chat_reset(client: FlaskClient):
    """POST /api/chat/reset clears active session state."""
    sid = "reset-client"
    client.post("/api/chat", json={"message": "Where is my order?", "session_id": sid})

    resp = client.post("/api/chat/reset", json={"session_id": sid})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "success"


def test_api_tickets_successful_submission(client: FlaskClient):
    """POST /api/tickets with complete valid payload returns 201 Created."""
    payload = {
        "customer_name": "Sarah Connor",
        "email": "sarah@example.com",
        "category": "Technical Support",
        "subject": "Login button unresponsive",
        "message": "When clicking submit on the login modal, nothing happens.",
        "order_reference": None,
        "demo_disclaimer_accepted": True,
    }
    resp = client.post("/api/tickets", json=payload)
    assert resp.status_code == 201
    data = resp.get_json()
    assert data["status"] == "success"
    assert "ticket" in data
    assert data["ticket"]["ticket_id"].startswith("TCK-")
    assert data["ticket"]["customer_name"] == "Sarah Connor"


def test_api_tickets_rejected_without_disclaimer(client: FlaskClient):
    """POST /api/tickets must reject submission if demo disclaimer is not acknowledged."""
    payload = {
        "customer_name": "Sarah Connor",
        "email": "sarah@example.com",
        "category": "Technical Support",
        "subject": "Login button unresponsive",
        "message": "When clicking submit on the login modal, nothing happens.",
        "demo_disclaimer_accepted": False,
    }
    resp = client.post("/api/tickets", json=payload)
    assert resp.status_code == 400
    data = resp.get_json()
    assert "acknowledge" in data["message"].lower()


def test_api_tickets_validation_failure(client: FlaskClient):
    """POST /api/tickets rejects invalid email or missing fields."""
    payload = {
        "customer_name": "S",  # too short
        "email": "bademail",
        "category": "Technical Support",
        "subject": "Sub",
        "message": "Msg",
        "demo_disclaimer_accepted": True,
    }
    resp = client.post("/api/tickets", json=payload)
    assert resp.status_code == 400
    data = resp.get_json()
    assert data["error"] == "Validation Error"


def test_api_nonexistent_route_404(client: FlaskClient):
    """Nonexistent routes return JSON 404."""
    resp = client.get("/api/nonexistent_path")
    assert resp.status_code == 404
    data = resp.get_json()
    assert data["error"] == "Resource not found"
