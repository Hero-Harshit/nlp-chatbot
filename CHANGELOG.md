# SupportSphere AI — Implementation Changelog

All notable changes and milestones in the development of the **SupportSphere AI** customer support system.

---

## [1.0.0] - 2026-10-09

### Added
- **Core Architecture & App Factory:**
  - Implemented `support_sphere/app.py` providing a robust Flask application factory (`create_app`).
  - Added REST API endpoints:
    - `GET /`: Serves the responsive customer chat UI.
    - `POST /api/chat`: Processes user messages with intent classification and workflow dispatch.
    - `POST /api/chat/reset`: Resets session state.
    - `POST /api/tickets`: Validates and persists support tickets into SQLite with unique IDs (`TCK-YYYYMMDD-XXXX`).
    - `GET /api/health`: Provides comprehensive component status checks.
    - `GET /api/orders/demo`: Exposes demonstration order dataset for quick testing.
  - Implemented HTTP security headers: `Content-Security-Policy`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `X-XSS-Protection: 1; mode=block`.
- **NLP Intent Classification Pipeline:**
  - Created `support_sphere/data/intents.json` featuring 16 intent classes with 335+ diverse training utterances.
  - Built `support_sphere/nlp/preprocessor.py` for contraction expansion, lowercasing, and text normalization.
  - Built `support_sphere/nlp/dataset_loader.py` with strict schema validation, duplicate tag checks, and SHA-256 checksum calculation.
  - Implemented `support_sphere/nlp/classifier.py` using scikit-learn `TfidfVectorizer` (unigrams + bigrams) and `LogisticRegression` (L-BFGS solver).
  - Built `support_sphere/nlp/model_registry.py` for model artifact serialization via `joblib`, metadata generation, and automatic staleness detection.
- **Multi-Turn Workflows & Conversation Management:**
  - Implemented `support_sphere/conversation/state_manager.py` for thread-safe, session-isolated state tracking with TTL expiration.
  - Built `support_sphere/conversation/order_service.py` to query fictional demo orders (`NC1001`–`NC1005`) and format clean status summaries.
  - Implemented `support_sphere/conversation/workflows.py` managing multi-turn dialogs:
    - Order tracking lookup with format validation and instant extraction.
    - Return request workflow (validating eligibility against delivery date and recording tickets).
    - Order cancellation workflow (checking `Processing` vs `Shipped`/`Delivered` status).
    - Human escalation with business hours and ticket modal trigger.
    - Global exit commands (`"cancel"`, `"exit"`, `"stop"`, `"nevermind"`) to abort in-progress workflows cleanly.
  - Implemented `support_sphere/conversation/conversation_engine.py` coordinating NLP predictions, confidence thresholding (0.45 cutoff), and polite honest fallbacks.
- **Persistence Layer:**
  - Built `support_sphere/persistence/db.py` for SQLite connection management and schema migration.
  - Built `support_sphere/persistence/ticket_repository.py` with rigorous input validation and parameterized queries.
- **Frontend User Experience:**
  - Created accessible semantic HTML5 in `support_sphere/templates/index.html`.
  - Built modern responsive theme in `support_sphere/static/css/style.css` featuring slate/indigo palette, micro-animations, visible focus rings, and reduced-motion support.
  - Created vanilla JavaScript client in `support_sphere/static/js/chat.js` implementing XSS-safe DOM construction using `textContent` and programmatic nodes, dynamic suggestion chips, and native `<dialog>` modals for Demo Orders and Support Tickets.
- **Automated Test Suite:**
  - Developed 72 automated pytest tests covering dataset validation, model serialization, conversation workflows, REST endpoints, SQLite transactions, XSS/SQLi security, and Playwright Chromium browser E2E tests.
  - Reached **93% test coverage** across the core Python application logic.
- **CLI Tools & Verification:**
  - Created `scripts/train_model.py` with 5-fold cross-validation reporting.
  - Created `scripts/evaluate_model.py` with a 17-scenario evaluation suite (achieving 100% test scenario accuracy).
  - Created `scripts/smoke_test.py` for live HTTP server health and endpoint verification.

### Fixed & Hardened
- **Windows Path Unicode Handling:** Configured `sys.stdout` and `sys.stderr` UTF-8 re-encoding to handle directory paths containing Unicode characters (`✔️`) without `UnicodeEncodeError`.
- **Application Control DLL Resolution:** Moved dependencies into user packages directory to comply with Windows Application Control policies.
- **Code Quality & Linter Compliance:** Resolved all ruff linting rules, replaced blind exception catches with specific types (`sqlite3.Error`, `OSError`, `json.JSONDecodeError`), and removed unused imports.
- **Pytest Fixture Scoping:** Migrated Playwright browser fixtures to module scope, ensuring clean setup and teardown without deprecation warnings.
