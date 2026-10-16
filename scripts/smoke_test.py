"""Live server smoke test script."""

import json
import sys
import urllib.error
import urllib.request

# Ensure stdout/stderr handle Unicode paths gracefully on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BASE_URL = "http://127.0.0.1:5000"


def test_endpoint(name: str, url: str, method: str = "GET", data: dict | None = None) -> bool:
    print(f"Testing {name} [{method} {url}]... ", end="")
    try:
        req_data = json.dumps(data).encode("utf-8") if data else None
        headers = {"Content-Type": "application/json"} if data else {}
        req = urllib.request.Request(url, data=req_data, headers=headers, method=method)

        with urllib.request.urlopen(req, timeout=5) as response:
            status = response.status
            body = response.read().decode("utf-8")
            if status in (200, 201):
                print(f"PASS ({status})")
                return True
            print(f"FAIL ({status}): {body[:100]}")
            return False
    except (urllib.error.URLError, OSError, TimeoutError) as err:
        print(f"ERROR: {err}")
        return False


def main():
    print("=" * 60)
    print("      SUPPORT SPHERE AI - LIVE SERVER SMOKE TEST")
    print("=" * 60)

    results = []
    results.append(test_endpoint("Homepage (GET /)", f"{BASE_URL}/"))
    results.append(test_endpoint("Health Check (GET /api/health)", f"{BASE_URL}/api/health"))
    results.append(test_endpoint("Demo Orders (GET /api/orders/demo)", f"{BASE_URL}/api/orders/demo"))
    results.append(
        test_endpoint(
            "Chat Greeting (POST /api/chat)",
            f"{BASE_URL}/api/chat",
            method="POST",
            data={"message": "Hello!", "session_id": "smoke-sess"},
        )
    )
    results.append(
        test_endpoint(
            "Chat Order Lookup (POST /api/chat)",
            f"{BASE_URL}/api/chat",
            method="POST",
            data={"message": "Where is order NC1001?", "session_id": "smoke-sess"},
        )
    )
    results.append(
        test_endpoint(
            "Create Ticket (POST /api/tickets)",
            f"{BASE_URL}/api/tickets",
            method="POST",
            data={
                "customer_name": "Smoke Tester",
                "email": "smoke@example.com",
                "category": "General Inquiry",
                "subject": "Live Server Smoke Verification",
                "message": "Validating live server ticket processing.",
                "demo_disclaimer_accepted": True,
            },
        )
    )

    passed = sum(results)
    total = len(results)
    print("=" * 60)
    print(f"Smoke Test Results: {passed}/{total} Passed ({passed/total*100:.0f}%)")
    print("=" * 60)

    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
