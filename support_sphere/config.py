"""Configuration settings for SupportSphere AI application."""

import os
from pathlib import Path

# Base project directory
BASE_DIR = Path(__file__).resolve().parent.parent


class Config:
    """Base configuration with default settings."""

    SECRET_KEY = os.environ.get(
        "SECRET_KEY", "supportsphere-ai-default-dev-secret-key-9823412"
    )
    DEMO_COMPANY_NAME = "NovaCart"
    MAX_CONTENT_LENGTH = 1 * 1024 * 1024  # 1 MB maximum payload limit
    MAX_MESSAGE_LENGTH = 1000
    MAX_TICKET_MESSAGE_LENGTH = 3000

    # Data paths
    DATA_DIR = BASE_DIR / "support_sphere" / "data"
    INTENTS_DATA_PATH = DATA_DIR / "intents.json"
    DEMO_ORDERS_PATH = DATA_DIR / "demo_orders.json"
    POLICIES_PATH = DATA_DIR / "policies.json"

    # Model paths
    MODEL_DIR = BASE_DIR / "models"
    MODEL_FILE = MODEL_DIR / "intent_model.joblib"
    MODEL_METADATA_FILE = MODEL_DIR / "model_metadata.json"

    # Database
    INSTANCE_DIR = BASE_DIR / "instance"
    DATABASE_PATH = INSTANCE_DIR / "tickets.db"

    # NLP Classification settings
    CONFIDENCE_THRESHOLD = float(os.environ.get("CONFIDENCE_THRESHOLD", "0.45"))

    # Logging
    LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO")
    TESTING = False
    DEBUG = False


class DevelopmentConfig(Config):
    """Development configuration."""

    DEBUG = True


class TestingConfig(Config):
    """Testing configuration with in-memory or temporary database."""

    TESTING = True
    DEBUG = False
    DATABASE_PATH = BASE_DIR / "instance" / "test_tickets.db"
    CONFIDENCE_THRESHOLD = 0.50


class ProductionConfig(Config):
    """Production configuration with strict environment checks."""

    DEBUG = False
    TESTING = False

    @classmethod
    def validate(cls):
        secret = os.environ.get("SECRET_KEY")
        if not secret or "dev" in secret.lower() or "default" in secret.lower():
            raise ValueError(
                "In production, a secure SECRET_KEY must be provided via environment variables."
            )


CONFIG_MAP = {
    "development": DevelopmentConfig,
    "testing": TestingConfig,
    "production": ProductionConfig,
}


def get_config(env_name: str | None = None) -> type[Config]:
    """Retrieve configuration class based on environment name."""
    if not env_name:
        env_name = os.environ.get("FLASK_ENV", "development").lower()
    return CONFIG_MAP.get(env_name, DevelopmentConfig)
