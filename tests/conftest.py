"""Shared pytest fixtures for SupportSphere AI tests."""

import sys
import tempfile
from collections.abc import Generator
from pathlib import Path

# Ensure root directory is on python path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

# Ensure stdout/stderr handle Unicode paths gracefully on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import pytest
from flask import Flask
from flask.testing import FlaskClient

from support_sphere.app import create_app
from support_sphere.config import Config, TestingConfig
from support_sphere.conversation.order_service import OrderService
from support_sphere.conversation.state_manager import StateManager
from support_sphere.nlp.classifier import IntentClassifier
from support_sphere.nlp.model_registry import ModelRegistry
from support_sphere.persistence.db import init_db
from support_sphere.persistence.ticket_repository import TicketRepository


@pytest.fixture(scope="session")
def trained_classifier() -> IntentClassifier:
    """Fixture providing a trained IntentClassifier instance for the test session."""
    return ModelRegistry.load_or_train(
        dataset_path=Config.INTENTS_DATA_PATH,
        model_path=Config.MODEL_FILE,
        metadata_path=Config.MODEL_METADATA_FILE,
        confidence_threshold=0.45,
    )


@pytest.fixture
def temp_db() -> Generator[Path, None, None]:
    """Fixture providing an isolated temporary SQLite database."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        temp_path = Path(f.name)

    init_db(temp_path)
    yield temp_path

    # Teardown
    if temp_path.exists():
        try:
            temp_path.unlink()
        except OSError:
            pass


@pytest.fixture
def ticket_repository(temp_db: Path) -> TicketRepository:
    """Fixture providing a TicketRepository backed by temp_db."""
    return TicketRepository(temp_db)


@pytest.fixture
def order_service() -> OrderService:
    """Fixture providing the demo OrderService."""
    return OrderService(Config.DEMO_ORDERS_PATH)


@pytest.fixture
def state_manager() -> StateManager:
    """Fixture providing an isolated StateManager."""
    return StateManager(ttl_seconds=300)


@pytest.fixture
def app(temp_db: Path) -> Flask:
    """Fixture creating an isolated test Flask application."""
    class CustomTestingConfig(TestingConfig):
        DATABASE_PATH = temp_db
        CONFIDENCE_THRESHOLD = 0.45

    application = create_app(CustomTestingConfig)
    return application


@pytest.fixture
def client(app: Flask) -> FlaskClient:
    """Fixture providing a Flask test client."""
    return app.test_client()
