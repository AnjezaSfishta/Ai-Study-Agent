"""
Configuration settings for the AI Study Agent.
All constants, paths, and environment variable handling are centralized here.
"""

import os
from pathlib import Path
from typing import Any
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ──────────────────────────────────────────────
# API Configuration
# ──────────────────────────────────────────────
GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
GOOGLE_GENAI_USE_VERTEXAI: bool = (
    os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "False").lower() == "true"
)
MODEL_PROVIDER: str = os.getenv("MODEL_PROVIDER", "ollama").strip().lower()

# ──────────────────────────────────────────────
# Model Configuration
# ──────────────────────────────────────────────
# Default is local Ollama, so the app can run without a cloud API key.
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
OLLAMA_BASE_URL: str = os.getenv(
    "OLLAMA_BASE_URL",
    os.getenv("OLLAMA_API_BASE", "http://localhost:11434"),
)
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")


def _build_default_model() -> Any:
    """Return an ADK-compatible model for the selected provider."""
    if MODEL_PROVIDER == "ollama":
        try:
            from google.adk.models.lite_llm import LiteLlm
        except ImportError as exc:
            raise RuntimeError(
                "Ollama mode requires LiteLLM support. Run: "
                "pip install -r requirements.txt"
            ) from exc
        os.environ.setdefault("OLLAMA_API_BASE", OLLAMA_BASE_URL)
        return LiteLlm(model=f"ollama_chat/{OLLAMA_MODEL}")

    if MODEL_PROVIDER == "gemini":
        return GEMINI_MODEL

    raise ValueError(
        "Unsupported MODEL_PROVIDER. Use 'ollama' for local free mode or "
        "'gemini' for Google AI Studio/Vertex AI."
    )


DEFAULT_MODEL: Any = _build_default_model()

# ──────────────────────────────────────────────
# File Upload Security
# ──────────────────────────────────────────────
MAX_FILE_SIZE_MB: int = 10
MAX_FILE_SIZE_BYTES: int = MAX_FILE_SIZE_MB * 1024 * 1024
ALLOWED_EXTENSIONS: set = {".pdf"}
# Every valid PDF starts with these 4 bytes
PDF_MAGIC_BYTES: bytes = b"%PDF"

# ──────────────────────────────────────────────
# Input Validation Limits
# ──────────────────────────────────────────────
# Max characters passed to the LLM context window
MAX_PDF_CHARS_FOR_LLM: int = 15_000
# Max characters for a user's chat question
MAX_QUESTION_LENGTH: int = 2_000

# ──────────────────────────────────────────────
# Quiz Settings
# ──────────────────────────────────────────────
DEFAULT_QUIZ_QUESTIONS: int = 10
MIN_QUIZ_QUESTIONS: int = 5
MAX_QUIZ_QUESTIONS: int = 20

# ──────────────────────────────────────────────
# Directory Paths
# ──────────────────────────────────────────────
BASE_DIR: Path = Path(__file__).parent
DATA_DIR: Path = BASE_DIR / "data"
QUIZZES_DIR: Path = DATA_DIR / "quizzes"
PROGRESS_DIR: Path = DATA_DIR / "progress"
UPLOADS_DIR: Path = DATA_DIR / "uploads"

# Ensure all data directories exist at import time
for _directory in [DATA_DIR, QUIZZES_DIR, PROGRESS_DIR, UPLOADS_DIR]:
    _directory.mkdir(parents=True, exist_ok=True)
