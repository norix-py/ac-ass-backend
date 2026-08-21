import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEST_ARTIFACTS = ROOT / "artifacts" / "test-runtime"
TEST_ARTIFACTS.mkdir(parents=True, exist_ok=True)

os.environ["AUTOACE_APP_ENV"] = "test"
os.environ["AUTOACE_LOG_JSON"] = "false"
os.environ["AUTOACE_LOG_LEVEL"] = "INFO"
os.environ["AUTOACE_ARTIFACTS_DIR"] = str(TEST_ARTIFACTS)
os.environ["AUTOACE_DATABASE_URL"] = f"sqlite:///{TEST_ARTIFACTS}/app.db"
os.environ["AUTOACE_CORS_ORIGINS"] = "http://localhost:5173"
# Unit tests stay on the fast deterministic path unless a test opts into ML heads.
os.environ["AUTOACE_LINGUISTIC_ENABLED"] = "false"
os.environ["AUTOACE_ACOUSTIC_SER_ENABLED"] = "false"
os.environ["AUTOACE_STRICT_MODELS"] = "false"

from app.config.settings import get_settings  # noqa: E402

get_settings.cache_clear()
