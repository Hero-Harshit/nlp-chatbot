"""Security tests: XSS prevention, SQL injection defense, oversized payloads, and privacy."""

from flask.testing import FlaskClient


def test_xss_payload_safety_in_chat(client: FlaskClient):
    """Chat endpoint should safely process and return XSS payloads as plain string without execution."""
    xss_payload = "<script>alert('pwned')</script><img src='x' onerror='alert(1)'>"
    resp = client.post("/api/chat", json={"message": xss_payload, "session_id": "sec-test"})
    assert resp.status_code == 200
    data = resp.get_json()
    # Ensure response does not crash and handles the string cleanly
    assert "reply" in data
    assert isinstance(data["reply"], str)


def test_xss_payload_safety_in_tickets(client: FlaskClient):
    """Ticket submission with HTML/XSS content is stored harmlessly as literal string."""
    xss_content = "<script>document.cookie</script>"
    payload = {
        "customer_name": "Security Auditor",
        "email": "sec@example.com",
        "category": "Other",
        "subject": "Testing XSS payload",
        "message": f"Message with {xss_content} payload",
        "demo_disclaimer_accepted": True,
    }
    resp = client.post("/api/tickets", json=payload)
    assert resp.status_code == 201
    data = resp.get_json()
    assert data["ticket"]["message"] == f"Message with {xss_content} payload"


def test_sql_injection_in_ticket_api(client: FlaskClient):
    """API resists SQL injection attacks in all text fields."""
    sqli = "' OR '1'='1'; DROP TABLE support_tickets; --"
    payload = {
        "customer_name": "SQLi Tester",
        "email": "sqli@example.com",
        "category": "Technical Support",
        "subject": sqli,
        "message": f"Payload {sqli}",
        "order_reference": sqli,
        "demo_disclaimer_accepted": True,
    }
    resp = client.post("/api/tickets", json=payload)
    assert resp.status_code == 201

    # Verify health endpoint still reports healthy database
    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200
    assert health_resp.get_json()["database_ready"] is True


def test_oversized_chat_message(client: FlaskClient):
    """Chat message exceeding maximum length limit returns a friendly length error."""
    huge_message = "A" * 1500
    resp = client.post("/api/chat", json={"message": huge_message, "session_id": "sec-test"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["intent"] == "oversized_input"
    assert "exceeds the allowed maximum length" in data["reply"]


def test_security_headers_present(client: FlaskClient):
    """Verify security headers are applied to HTTP responses."""
    resp = client.get("/")
    assert resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert resp.headers.get("X-Frame-Options") == "DENY"
    assert resp.headers.get("X-XSS-Protection") == "1; mode=block"
    assert "default-src 'self'" in resp.headers.get("Content-Security-Policy", "")
