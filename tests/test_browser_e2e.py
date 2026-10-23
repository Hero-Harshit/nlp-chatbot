"""End-to-end browser tests using Playwright Chromium."""

import socket
import threading
import time
from collections.abc import Generator

import pytest
from werkzeug.serving import make_server

try:
    from playwright.sync_api import Browser, Page, sync_playwright
    PLAYWRIGHT_AVAILABLE = True
except ImportError:
    PLAYWRIGHT_AVAILABLE = False

from support_sphere.app import create_app
from support_sphere.config import TestingConfig


def get_free_port() -> int:
    """Find an available port on localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def live_server_url(tmp_path_factory) -> Generator[str, None, None]:
    """Launch a live instance of the Flask app on a free port in a background thread."""
    temp_dir = tmp_path_factory.mktemp("browser_e2e_db")
    db_file = temp_dir / "e2e_tickets.db"

    class E2EConfig(TestingConfig):
        DATABASE_PATH = db_file
        CONFIDENCE_THRESHOLD = 0.45

    app = create_app(E2EConfig)
    port = get_free_port()
    server = make_server("127.0.0.1", port, app)

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    url = f"http://127.0.0.1:{port}"
    time.sleep(0.5)  # Allow server to bind and start

    yield url

    server.shutdown()
    thread.join(timeout=2.0)


@pytest.fixture(scope="module")
def browser() -> Generator["Browser", None, None]:
    if not PLAYWRIGHT_AVAILABLE:
        pytest.skip("Playwright is not installed.")
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True)
        yield b
        b.close()


@pytest.fixture
def page(browser: "Browser") -> Generator["Page", None, None]:
    context = browser.new_context(viewport={"width": 1280, "height": 800})
    p = context.new_page()
    yield p
    context.close()


@pytest.mark.skipif(not PLAYWRIGHT_AVAILABLE, reason="Playwright is not installed.")
class TestBrowserE2E:
    """Browser-level automated user journey tests."""

    def test_homepage_loads_and_displays_elements(self, page: "Page", live_server_url: str):
        """Verify page title, branding, disclaimer banner, and welcome message."""
        page.goto(live_server_url)
        assert "SupportSphere AI" in page.title()

        # Check disclaimer banner
        banner = page.locator(".demo-banner")
        assert banner.is_visible()
        assert "PORTFOLIO DEMO" in banner.text_content()

        # Check initial welcome message
        welcome = page.locator(".message-row.assistant .message-body")
        assert welcome.is_visible()
        assert "NovaCart Customer Support" in welcome.text_content()

        # Check suggested topic chips
        chips = page.locator(".chip-btn")
        assert chips.count() >= 4

    def test_send_message_via_suggested_chip(self, page: "Page", live_server_url: str):
        """Clicking a suggested topic chip sends query and displays assistant reply."""
        page.goto(live_server_url)

        # Click "Where is my order?" chip
        chip = page.locator(".chip-btn", has_text="Where is my order?").first
        chip.click()

        # User message should be rendered in chat
        user_msg = page.locator(".message-row.user").last
        assert "Where is my order?" in user_msg.text_content()

        # Wait for assistant response
        page.wait_for_selector(".message-row.assistant:nth-child(3)", timeout=5000)
        assistant_reply = page.locator(".message-row.assistant").last
        assert "Please enter your order ID" in assistant_reply.text_content()

    def test_multi_turn_order_lookup(self, page: "Page", live_server_url: str):
        """User enters order ID and retrieves demo order details."""
        page.goto(live_server_url)

        # Send tracking question
        page.fill("#messageInput", "Where is my order?")
        page.click("#sendBtn")

        page.wait_for_selector(".message-row.assistant:nth-child(3)", timeout=5000)

        # Provide valid demo order ID NC1001
        page.fill("#messageInput", "NC1001")
        page.click("#sendBtn")

        page.wait_for_selector(".message-row.assistant:nth-child(5)", timeout=5000)
        final_reply = page.locator(".message-row.assistant").last
        content = final_reply.text_content()
        assert "Demonstration Order Record: NC1001" in content
        assert "Processing" in content
        assert "Alex Mercer" in content

    def test_demo_orders_modal_and_quick_action(self, page: "Page", live_server_url: str):
        """Open demo orders modal and trigger a tracking query from the reference list."""
        page.goto(live_server_url)

        # Open modal
        page.click("#viewDemoDataBtn")
        page.wait_for_selector("#demoOrdersModal[open]", timeout=3000)

        # Click Track on NC1002
        track_btn = page.locator(".demo-order-card[data-order='NC1002'] .use-order-btn")
        track_btn.click()

        # Modal should close and message should be sent
        page.wait_for_selector(".message-row.assistant:nth-child(3)", timeout=5000)
        last_reply = page.locator(".message-row.assistant").last.text_content()
        assert "NC1002" in last_reply
        assert "Shipped" in last_reply

    def test_submit_support_ticket_modal(self, page: "Page", live_server_url: str):
        """Open ticket dialog, fill form, acknowledge disclaimer, and submit successfully."""
        page.goto(live_server_url)

        # Open ticket modal
        page.click("#openTicketBtn")
        page.wait_for_selector("#ticketModal[open]", timeout=3000)

        # Fill out form fields
        page.fill("#ticketName", "Bruce Wayne")
        page.fill("#ticketEmail", "bruce@wayne-enterprises.demo")
        page.select_option("#ticketCategory", "General Inquiry")
        page.fill("#ticketSubject", "Inquiry regarding bulk corporate orders")
        page.fill("#ticketMessage", "We are interested in purchasing NovaFit trackers for our employees.")
        page.check("#ticketDisclaimerAck")

        # Submit
        page.click("#submitTicketBtn")

        # Verify success alert inside modal
        page.wait_for_selector(".alert-box.alert-success", timeout=5000)
        success_alert = page.locator(".alert-box.alert-success")
        assert "created successfully in local SQLite" in success_alert.text_content()

        # Verify confirmation message was added to chat history
        chat_confirm = page.locator(".message-row.assistant").last.text_content()
        assert "Your support ticket has been submitted" in chat_confirm
        assert "TCK-" in chat_confirm

    def test_xss_protection_in_browser_rendering(self, page: "Page", live_server_url: str):
        """Untrusted HTML/script characters must render safely as text without alert popup."""
        page.goto(live_server_url)

        dialog_fired = False

        def handle_dialog(dialog):
            nonlocal dialog_fired
            dialog_fired = True
            dialog.dismiss()

        page.on("dialog", handle_dialog)

        # Send malicious script string
        malicious = "<script>alert('pwned')</script>"
        page.fill("#messageInput", malicious)
        page.click("#sendBtn")

        page.wait_for_selector(".message-row.user", timeout=3000)
        user_body = page.locator(".message-row.user .message-body").last

        # Must appear as plain text, not executed as a script
        assert "<script>" in user_body.inner_text()
        assert dialog_fired is False

    def test_chat_reset_flow(self, page: "Page", live_server_url: str):
        """Clicking New Chat clears the history and resets back to welcome state."""
        page.goto(live_server_url)

        # Send a message
        page.fill("#messageInput", "Hello assistant")
        page.click("#sendBtn")
        page.wait_for_selector(".message-row.assistant:nth-child(3)", timeout=5000)

        # Click New Chat
        page.click("#resetChatBtn")
        time.sleep(0.3)

        # History should contain only the new welcome message
        messages = page.locator(".message-row")
        assert messages.count() == 1
        assert "Fresh conversation started" in messages.first.text_content()

    def test_mobile_responsive_viewport(self, page: "Page", live_server_url: str):
        """Verify layout renders without horizontal overflow on mobile screen width."""
        page.set_viewport_size({"width": 375, "height": 667})
        page.goto(live_server_url)

        # Check body scroll width equals viewport width (no horizontal overflow)
        scroll_width = page.evaluate("() => document.documentElement.scrollWidth")
        client_width = page.evaluate("() => document.documentElement.clientWidth")
        assert scroll_width <= client_width + 1  # within 1px tolerance
