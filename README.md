# SupportSphere AI

> **Intelligent Customer Support Assistant for NovaCart E-Commerce**  
> Built with Python, Flask, scikit-learn NLP (TF-IDF & Logistic Regression), SQLite, and Vanilla HTML5/CSS3/JavaScript.

[![Tests](https://img.shields.io/badge/tests-72%20passed-success.svg)](#automated-testing)
[![Coverage](https://img.shields.io/badge/coverage-93%25-brightgreen.svg)](#automated-testing)
[![Code Quality](https://img.shields.io/badge/linter-ruff%20passed-blue.svg)](#code-quality)

---

## 1. Project Overview & Mission

**SupportSphere AI** is a professional-grade AI/ML portfolio demonstration designed to solve real-world e-commerce customer support challenges. Operating on behalf of **NovaCart** (a fictional lifestyle and electronics store), SupportSphere AI combines genuine Machine Learning intent classification with deterministic multi-turn business logic.

Unlike basic bots that rely solely on hardcoded keyword string-matching or opaque cloud LLM API wrappers, SupportSphere AI:
1. **Trains a local scikit-learn classification pipeline** directly on conversational patterns.
2. **Evaluates confidence probabilities** and applies strict thresholds to reject ambiguous or out-of-scope input.
3. **Manages multi-turn state machines** for order tracking, return requests, order cancellations, and support escalation.
4. **Persists support tickets safely in SQLite** using parameterized SQL.
5. **Enforces defense-in-depth security** against XSS attacks, SQL injection, and payload overflow.

> [!NOTE]  
> **Demonstration Data Notice:**  
> All orders, customer accounts, carrier names, and support tickets in this project are strictly fictional. Submitting a ticket saves the record to a local SQLite database and does not contact real customer service personnel or external commerce systems.

---

## 2. Technology Stack

- **Backend Web Server & REST API:** Python 3.11+ / 3.13, Flask 3.1, Werkzeug
- **NLP & Machine Learning:** scikit-learn (`TfidfVectorizer`, `LogisticRegression`), NumPy, joblib
- **Database & Persistence:** SQLite3 (standard library), thread-safe connection management
- **Frontend Interface:** HTML5, CSS3 (Modern Responsive Theme), Vanilla JavaScript (XSS-safe DOM)
- **Automated Testing Suite:** pytest (v9.1+), pytest-cov, Playwright Chromium for E2E browser automation
- **Code Quality & Verification:** ruff linter, Python `compileall`

---

## 3. Architecture & Project Structure

```
NLP Chatbot/
├── support_sphere/               # Core application package
│   ├── __init__.py
│   ├── app.py                    # Flask application factory, routes, error handlers, security headers
│   ├── config.py                 # Configuration classes (Dev, Test, Prod)
│   ├── data/
│   │   ├── intents.json          # 16+ intent definitions with 335+ training patterns
│   │   ├── demo_orders.json      # Fictional demonstration orders (NC1001–NC1005)
│   │   └── policies.json         # Business policies (shipping, returns, refunds, hours)
│   ├── nlp/
│   │   ├── __init__.py
│   │   ├── preprocessor.py       # Contraction expansion, lowercasing, text normalization
│   │   ├── dataset_loader.py     # Schema validation, duplicate checks, SHA-256 hash calculation
│   │   ├── classifier.py         # TF-IDF + LogisticRegression pipeline with probability calibration
│   │   └── model_registry.py     # Model serialization, metadata tracking, and stale detection
│   ├── conversation/
│   │   ├── __init__.py
│   │   ├── state_manager.py      # Session-isolated conversation state tracker
│   │   ├── order_service.py      # Demo order querying and human-friendly formatting
│   │   ├── workflows.py          # Multi-turn workflows (tracking, returns, cancellations)
│   │   └── conversation_engine.py# Central coordinator connecting NLP, states, and responses
│   ├── persistence/
│   │   ├── __init__.py
│   │   ├── db.py                 # SQLite schema initialization and connection helpers
│   │   └── ticket_repository.py  # Support ticket validation and parameterized CRUD
│   ├── static/
│   │   ├── css/
│   │   │   └── style.css         # Modern, responsive, accessible dark/slate design system
│   │   └── js/
│   │       └── chat.js           # Safe textContent DOM renderer, modal controls, API client
│   └── templates/
│       └── index.html            # Semantic HTML5 template with ARIA attributes and dialogs
├── models/                       # Generated model artifacts (.joblib + metadata.json)
├── instance/                     # SQLite database storage (tickets.db)
├── scripts/
│   ├── train_model.py            # CLI script to train, evaluate, and save the classifier
│   ├── evaluate_model.py         # Detailed test-query evaluation diagnostic report
│   └── smoke_test.py             # Live HTTP server verification script
├── tests/
│   ├── conftest.py               # Shared pytest fixtures (temp db, client, test classifier)
│   ├── test_nlp_dataset.py       # Dataset schema, duplicate tags, pattern validations
│   ├── test_nlp_model.py         # Preprocessing, classifier training, serialization, staleness
│   ├── test_conversation.py      # Workflows, multi-turn states, order lookup, fallbacks
│   ├── test_api.py               # Flask endpoints (/api/chat, /api/tickets, /api/health)
│   ├── test_persistence.py       # SQLite transactions, parameterized queries, unique IDs
│   ├── test_security.py          # XSS payload safety, SQL injection protection, limits
│   ├── test_coverage_edge_cases.py# Edge conditions for config, expired sessions, errors
│   └── test_browser_e2e.py       # Playwright browser end-to-end integration tests
├── .env.example                  # Safe configuration defaults template
├── .gitignore                    # Git ignore rules for caches, db, virtual environments
├── requirements.txt              # Production Python dependencies
├── requirements-dev.txt          # Development, linting, and testing dependencies
└── README.md                     # Comprehensive documentation
```

---

## 4. How the AI/ML NLP Pipeline Works

### A. Training Dataset (`intents.json`)
The dataset is structured as a versioned JSON document defining 16 distinct intent classes:
1. `greeting` (e.g., "Hello", "Good morning", "Hi NovaCart assistant")
2. `general_assistance` (e.g., "What can you do?", "How can you help me?")
3. `order_tracking` (e.g., "Where is my order?", "Track package NC1001")
4. `shipping_delivery_times` (e.g., "How long does delivery take?")
5. `shipping_charges` (e.g., "How much is shipping?", "Is delivery free over $50?")
6. `return_policy` (e.g., "What is your return policy?", "Can I return items within 30 days?")
7. `refund_policy` (e.g., "When will I get my refund?", "How long until money hits my bank?")
8. `order_cancellation` (e.g., "I want to cancel my order", "Can I cancel NC1001?")
9. `payment_methods` (e.g., "What payment methods are accepted?", "Do you take Apple Pay?")
10. `product_information` (e.g., "Do you have a warranty?", "Are products authentic?")
11. `account_login` (e.g., "I forgot my password", "Cannot log into my account")
12. `contact_human` (e.g., "Can I speak to a real person?", "Connect me to support")
13. `business_hours` (e.g., "What are your business hours?", "Are you open on Saturday?")
14. `thank_you` (e.g., "Thank you so much", "Appreciate your help")
15. `goodbye` (e.g., "Goodbye", "Have a great day")
16. `unsupported_out_of_scope` (e.g., "Write a poem about space", "Who is the president?")

### B. Preprocessing & Normalization
Incoming text passes through `support_sphere.nlp.preprocessor.clean_text`:
- Expands common English contractions (`"I'm"` $\rightarrow$ `"i am"`, `"can't"` $\rightarrow$ `"cannot"`, `"where's"` $\rightarrow$ `"where is"`).
- Normalizes casing to lowercase.
- Strips extraneous non-alphanumeric punctuation while maintaining standard word spacing.

### C. Vectorization & Classification
- **TF-IDF Vectorizer:** Extracts word unigrams and bigrams (`ngram_range=(1, 2)`) with sublinear term-frequency scaling (`sublinear_tf=True`) to diminish the dominance of repetitive words.
- **Logistic Regression Classifier:** Fits a multi-class logistic model (`C=8.0`, `solver='lbfgs'`). Using `predict_proba`, the model calculates a posterior probability distribution across all 16 intent classes.

### D. Confidence Thresholding & Safe Fallback
- Uniform distribution across 16 classes is $1 / 16 = 0.0625$ (6.25%).
- A configurable confidence threshold (default: `0.45` to `0.55`) is applied to `max(predict_proba)`.
- If the highest predicted probability is below the threshold, or if the predicted class is `unsupported_out_of_scope`, the engine routes to an **honest fallback**:
  - The assistant politely informs the user that it did not understand the request.
  - It lists the specific topics NovaCart can help with.
  - It renders clickable quick-reply chips and offers the ticket form.
  - It **never invents** fake tracking dates, policies, or account details.

### E. Model Staleness Detection
When the model is trained, `ModelRegistry` calculates the SHA-256 checksum of `intents.json` and records it in `models/model_metadata.json`. If a developer edits `intents.json`, `is_model_stale()` automatically detects the checksum mismatch and retrains the model on application launch without silent drift.

---

## 5. Multi-Turn Business Workflows

When an intent requires multi-step interaction, `ConversationEngine` transitions the client's session into a specific workflow state:

| Workflow | Initial State | Intermediate States | Completion Action |
|---|---|---|---|
| **Order Tracking** | `TRACKING_AWAIT_ORDER_ID` | Formats and displays status from demo dataset | Resets to `IDLE` |
| **Return Request** | `RETURN_AWAIT_ORDER_ID` | `RETURN_AWAIT_REASON` | Creates a Return Ticket in SQLite (`TCK-...`) and resets to `IDLE` |
| **Order Cancellation** | `CANCEL_AWAIT_ORDER_ID` | Validates status (`Processing` vs `Shipped`) | If Processing, creates Cancel Ticket in SQLite; resets to `IDLE` |
| **Human Escalation** | Direct | Offers support hours & ticket form | Opens Ticket Dialog |

Users can exit any in-progress workflow at any prompt by simply typing `"cancel"`, `"exit"`, `"stop"`, or `"nevermind"`.

---

## 6. Demonstration Order Dataset

The demo dataset (`support_sphere/data/demo_orders.json`) contains representative order scenarios:

| Order ID | Customer | Status | Details / Testing Scenario |
|---|---|---|---|
| **`NC1001`** | Alex Mercer | **Processing** | Eligible for order cancellation request. |
| **`NC1002`** | Jordan Lee | **Shipped** | In transit via ApexExpress (Demo); cannot be cancelled. |
| **`NC1003`** | Samira Patel | **Delivered** | Delivered recently; eligible for return request workflow. |
| **`NC1004`** | Taylor Hayes | **Cancelled** | Previously cancelled order; return/cancel rejected. |
| **`NC1005`** | Morgan Rivera | **Delivered** | Delivered >30 days ago; return rejected due to expired policy. |

---

## 7. Installation & Setup Guide

### Prerequisites
- Python 3.11, 3.12, or 3.13 installed on your system.
- Node.js (optional, only for running headless browser tests if Playwright is used).

### Step 1: Clone or Navigate to the Repository
```powershell
# Windows PowerShell
cd "d:\All Codes ✔️\NLP Chatbot"
```

### Step 2: Install Dependencies
Install dependencies directly or using `--user`:
```powershell
# Core production dependencies
python -m pip install -r requirements.txt

# Development, testing, and linting dependencies
python -m pip install -r requirements-dev.txt
```

### Step 3: Install Playwright Chromium (For Browser Tests)
```powershell
python -m playwright install chromium
```

### Step 4: Train the NLP Intent Model
Train the model artifact and verify cross-validation:
```powershell
python scripts/train_model.py
```
*Output will display the classification report, 5-fold cross-validation accuracy, and save `models/intent_model.joblib`.*

---

## 8. Launching the Application

Start the local Flask development server:
```powershell
python support_sphere/app.py
```
Open your browser and navigate to:
```
http://127.0.0.1:5000/
```

---

## 9. Automated Testing & Verification

The project includes 72 automated test scenarios covering every layer of the architecture.

### A. Run All Automated Tests
```powershell
python -m pytest tests/ -v
```

### B. Run Test Suite with Code Coverage
```powershell
python -m pytest tests/ --cov=support_sphere --cov-report=term-missing
```
*Current measured test coverage: **93%**.*

### C. Run Browser End-to-End Tests (Playwright)
```powershell
python -m pytest tests/test_browser_e2e.py -v
```
*Automates real headless Chromium scenarios for chat messaging, modal opening, ticket submission, XSS safety, and mobile layout.*

### D. Run Code Quality & Lint Checks (Ruff)
```powershell
python -m ruff check .
```

### E. Run Live Server Smoke Tests
With the server running in another terminal:
```powershell
python scripts/smoke_test.py
```

---

## 10. How to Customize and Extend

### Adding a New Intent
1. Open `support_sphere/data/intents.json`.
2. Add a new intent object to the `"intents"` array:
   ```json
   {
     "tag": "store_locations",
     "description": "Customer asks about physical retail stores.",
     "patterns": [
       "Where are your physical stores?",
       "Do you have a store near me?",
       "Retail store locations",
       "Can I visit a NovaCart outlet?"
     ],
     "responses": [
       "NovaCart is currently an online-only e-commerce platform. All products ship directly from our central fulfillment warehouses!"
     ],
     "workflow": null
   }
   ```
3. Retrain the model:
   ```powershell
   python scripts/train_model.py
   ```
   *(The server will also automatically detect the updated dataset hash and retrain upon restart).*

### Adding a Fictional Demo Order
1. Open `support_sphere/data/demo_orders.json`.
2. Add a new entry to the `"orders"` array with an ID formatted like `NC1006`:
   ```json
   {
     "order_id": "NC1006",
     "customer_name": "Robin Vance",
     "status": "Processing",
     "order_date": "2026-10-09",
     "estimated_delivery": "2026-10-14",
     "items": [
       {"name": "NovaSound Bluetooth Speaker", "qty": 1, "price": 59.99}
     ],
     "total": 59.99,
     "shipping_carrier": "SwiftPost (Demo)",
     "tracking_number": "TRK-DEMO-55106",
     "can_cancel": true,
     "can_return": false
   }
   ```

### Inspecting Local Support Tickets
Support tickets are saved in SQLite at `instance/tickets.db`. To view them safely using Python:
```python
import sqlite3
conn = sqlite3.connect("instance/tickets.db")
rows = conn.execute("SELECT ticket_id, customer_name, category, subject, created_at FROM support_tickets").fetchall()
for r in rows:
    print(r)
conn.close()
```

---

## 11. Security & Privacy Architecture

- **XSS Defense:** The JavaScript frontend renders assistant text and customer messages strictly through `textContent` and programmatic DOM nodes (`createElement`). Untrusted strings are never passed to `innerHTML`.
- **SQL Injection Defense:** All database queries in `ticket_repository.py` use parameterized queries (`?` place-holders).
- **HTTP Security Headers:** Includes `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `X-XSS-Protection`, and `Content-Security-Policy`.
- **Privacy Conscious Diagnostics:** Application logs record only anonymized session IDs, predicted intent tags, and confidence scores. No customer names, email addresses, or raw ticket messages are written to log files.
- **Payload Limits:** Flask limits incoming request bodies to 1 MB (`MAX_CONTENT_LENGTH`), and chat inputs are truncated/validated to 1,000 characters maximum.

---

## 12. Limitations & Future Roadmap

### Current Limitations
- **Demonstration Scope:** The system operates exclusively with local simulated data. It does not integrate with real payment gateways (Stripe), shipping carriers (FedEx/UPS APIs), or commercial CRM platforms (Zendesk).
- **Deterministic State Machine:** Multi-turn workflows follow fixed steps. Switching topics mid-workflow requires typing `"cancel"` or completing the active step.
- **Local SQLite Storage:** Tickets are stored locally for portfolio evaluation, not synchronized to external cloud databases.

### Future Roadmap
1. Contextual Intent Memory: Multi-intent recognition allowing compound queries (e.g. "Track order NC1001 and tell me how long shipping takes").
2. Bi-directional Webhooks: Simulating outbound customer emails with receipt and ticket status links.
3. Fast Embeddings Hybrid Search: Complementing TF-IDF with local sentence-transformers (e.g. `all-MiniLM-L6-v2`) for expanded semantic search over large knowledge bases.
