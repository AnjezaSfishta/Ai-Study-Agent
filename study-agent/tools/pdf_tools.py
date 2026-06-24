"""
PDF Processing Tools
====================
Handles PDF text extraction, file validation, and input sanitisation.
Security features:
  - Magic-byte check (not just extension)
  - File-size enforcement
  - Prompt-injection pattern stripping
  - Path-traversal prevention on saves
"""

import hashlib
import io
import re
from pathlib import Path

import pdfplumber

from config import (
    MAX_FILE_SIZE_BYTES,
    MAX_FILE_SIZE_MB,
    PDF_MAGIC_BYTES,
    UPLOADS_DIR,
)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_pdf_file(file_bytes: bytes, filename: str) -> dict:
    """
    Validate that the uploaded file is a safe, readable PDF.

    Args:
        file_bytes: Raw bytes of the uploaded file.
        filename:   Original file name supplied by the browser.

    Returns:
        {"valid": bool, "message": str}
    """
    # 1. Extension check
    if not filename.lower().endswith(".pdf"):
        return {"valid": False, "message": "Only .pdf files are accepted."}

    # 2. Size check
    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        return {
            "valid": False,
            "message": f"File exceeds the {MAX_FILE_SIZE_MB} MB limit "
                       f"({len(file_bytes) / 1_048_576:.1f} MB received).",
        }

    # 3. Magic-byte check — a valid PDF always starts with "%PDF"
    if len(file_bytes) < 4 or not file_bytes[:4].startswith(PDF_MAGIC_BYTES):
        return {
            "valid": False,
            "message": "Invalid file content. The file does not appear to be a PDF.",
        }

    # 4. Heuristic: reject files with suspiciously large null-byte runs
    if b"\x00" * 512 in file_bytes:
        return {
            "valid": False,
            "message": "Suspicious binary content detected. Upload rejected.",
        }

    return {"valid": True, "message": "File is valid."}


# ---------------------------------------------------------------------------
# Sanitisation
# ---------------------------------------------------------------------------

# Patterns that may be used to hijack the LLM's system prompt.
# NOTE: Do NOT include inline (?i) flags here — use re.IGNORECASE on compile
# so the flag applies to the whole joined pattern (required by Python 3.11+).
_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions?",
    r"forget\s+(all\s+)?your\s+instructions?",
    r"new\s+instructions?\s*:",
    r"system\s+prompt\s*:",
    r"\[INST\]",
    r"<\|im_start\|>",
    r"<\|im_end\|>",
    r"<\|.*?\|>",
    r"act\s+as\s+(a|an)\s+",
    r"you\s+are\s+now\s+(a|an)\s+",
    r"jailbreak",
    r"DAN\s+mode",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)


def sanitize_text(text: str) -> str:
    """
    Strip potential prompt-injection patterns from extracted PDF text.

    Args:
        text: Raw text string from the PDF.

    Returns:
        Sanitised text safe to embed in an LLM prompt.
    """
    # Replace injection patterns with a harmless placeholder
    text = _INJECTION_RE.sub("[CONTENT_FILTERED]", text)
    # Collapse excessive blank lines (≥4 newlines → 2)
    text = re.sub(r"\n{4,}", "\n\n", text)
    # Collapse excessive spaces (≥5 spaces → 1)
    text = re.sub(r" {5,}", " ", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def extract_text_from_pdf(pdf_bytes: bytes) -> dict:
    """
    Extract all readable text from a PDF byte buffer.

    Args:
        pdf_bytes: Raw PDF content.

    Returns:
        On success: {"status": "success", "text": str, "page_count": int, "char_count": int}
        On failure: {"status": "error",   "message": str, "text": "", "page_count": 0}
    """
    try:
        text_parts: list[str] = []
        page_count = 0

        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            page_count = len(pdf.pages)
            for page_num, page in enumerate(pdf.pages, start=1):
                page_text = page.extract_text()
                if page_text and page_text.strip():
                    text_parts.append(f"--- Page {page_num} ---\n{page_text}")

        if not text_parts:
            return {
                "status": "error",
                "message": (
                    "No readable text found. "
                    "The PDF may be image-based or password-protected."
                ),
                "text": "",
                "page_count": page_count,
            }

        full_text = "\n\n".join(text_parts)
        sanitised = sanitize_text(full_text)

        return {
            "status": "success",
            "text": sanitised,
            "page_count": page_count,
            "char_count": len(sanitised),
        }

    except Exception as exc:  # noqa: BLE001
        return {
            "status": "error",
            "message": f"PDF extraction failed: {exc}",
            "text": "",
            "page_count": 0,
        }


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

def save_uploaded_pdf(pdf_bytes: bytes, filename: str) -> dict:
    """
    Persist an uploaded PDF to the uploads directory under a content-hash name.

    Args:
        pdf_bytes: Raw PDF content.
        filename:  Original file name (used only for the readable suffix).

    Returns:
        {"status": "success", "file_path": str} or {"status": "error", "message": str}
    """
    try:
        file_hash = hashlib.sha256(pdf_bytes).hexdigest()[:16]
        safe_stem = re.sub(r"[^a-zA-Z0-9_\-]", "_", Path(filename).stem)[:50]
        safe_name = f"{file_hash}_{safe_stem}.pdf"

        # Resolve and verify the destination stays inside UPLOADS_DIR
        destination = (UPLOADS_DIR / safe_name).resolve()
        if not str(destination).startswith(str(UPLOADS_DIR.resolve())):
            return {"status": "error", "message": "Path traversal attempt rejected."}

        destination.write_bytes(pdf_bytes)
        return {"status": "success", "file_path": str(destination)}

    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "message": str(exc)}
