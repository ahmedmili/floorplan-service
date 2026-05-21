import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]
APP_HOST = os.getenv("APP_HOST", "0.0.0.0")
APP_PORT = int(os.getenv("APP_PORT", "8101"))
APP_RELOAD = os.getenv("APP_RELOAD", "1").lower() in {"1", "true", "yes", "on"}

