"""
File Management Tools
=====================
Utilities for listing, deleting, and inspecting files in the data directory.

Security: all path operations are resolved and checked against their
          allowed parent directory before any I/O is performed.
"""

import json
from pathlib import Path

from config import DATA_DIR, UPLOADS_DIR, QUIZZES_DIR


def list_uploaded_files() -> dict:
    """
    List all PDF files currently stored in the uploads directory.

    Returns:
        {"status": "success", "files": list[dict]}
        Each dict has: name, size_kb, modified (ISO string), path
    """
    try:
        files = [
            {
                "name": f.name,
                "size_kb": round(f.stat().st_size / 1024, 2),
                "modified": f.stat().st_mtime,
                "path": str(f),
            }
            for f in sorted(
                UPLOADS_DIR.glob("*.pdf"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
        ]
        return {"status": "success", "files": files}

    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "message": str(exc)}


def delete_uploaded_file(filename: str) -> dict:
    """
    Delete a PDF from the uploads directory.

    Path-traversal protection: the resolved target must remain inside
    UPLOADS_DIR; any attempt to escape is rejected.

    Args:
        filename: Name of the file to delete (not a full path).

    Returns:
        {"status": "success", "message": str} or {"status": "error", "message": str}
    """
    try:
        target = (UPLOADS_DIR / filename).resolve()
        uploads_resolved = UPLOADS_DIR.resolve()

        # Security: prevent path traversal
        if not str(target).startswith(str(uploads_resolved)):
            return {"status": "error", "message": "Access denied: invalid file path."}

        if not target.exists():
            return {"status": "error", "message": f"File '{filename}' not found."}

        target.unlink()
        return {"status": "success", "message": f"'{filename}' deleted successfully."}

    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "message": str(exc)}


def delete_quiz_file(quiz_id: str) -> dict:
    """
    Delete a quiz result JSON file by quiz ID.

    Args:
        quiz_id: The 8-character hex quiz identifier.

    Returns:
        {"status": "success"} or {"status": "error", "message": str}
    """
    try:
        # Allow only hex characters in the quiz_id to prevent path injection
        if not all(c in "0123456789abcdefABCDEF" for c in quiz_id):
            return {"status": "error", "message": "Invalid quiz ID format."}

        target = (QUIZZES_DIR / f"quiz_{quiz_id}.json").resolve()
        quizzes_resolved = QUIZZES_DIR.resolve()

        if not str(target).startswith(str(quizzes_resolved)):
            return {"status": "error", "message": "Access denied."}

        if not target.exists():
            return {"status": "error", "message": f"Quiz '{quiz_id}' not found."}

        target.unlink()
        return {"status": "success", "message": f"Quiz '{quiz_id}' deleted."}

    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "message": str(exc)}


def get_storage_stats() -> dict:
    """
    Return high-level storage statistics for the data directory.

    Returns:
        {"status": "success", "total_size_mb": float, "quiz_count": int, "pdf_count": int}
    """
    try:
        total_bytes = sum(
            f.stat().st_size for f in DATA_DIR.rglob("*") if f.is_file()
        )
        quiz_count = len(list(QUIZZES_DIR.glob("quiz_*.json")))
        pdf_count = len(list(UPLOADS_DIR.glob("*.pdf")))

        return {
            "status": "success",
            "total_size_mb": round(total_bytes / 1_048_576, 2),
            "quiz_count": quiz_count,
            "pdf_count": pdf_count,
        }

    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "message": str(exc)}
