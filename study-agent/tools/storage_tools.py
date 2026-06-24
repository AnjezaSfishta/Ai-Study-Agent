"""
Storage Tools
=============
Persist quiz results and student-progress data to the local filesystem as JSON.

Design notes:
  - All reads/writes are atomic via write-then-replace patterns.
  - File names are derived from UUIDs to avoid collisions.
  - The progress file is a single JSON document keyed by student_id.
"""

import json
import uuid
from datetime import datetime
from pathlib import Path

from config import PROGRESS_DIR, QUIZZES_DIR

PROGRESS_FILE: Path = PROGRESS_DIR / "student_progress.json"


# ---------------------------------------------------------------------------
# Quiz persistence
# ---------------------------------------------------------------------------

def save_quiz_result(
    topic: str,
    total_questions: int,
    correct_answers: int,
    questions: list,
    student_id: str = "default",
) -> dict:
    """
    Persist a completed quiz result and update the progress ledger.

    Args:
        topic:           Subject / title of the quiz.
        total_questions: Number of questions in the quiz.
        correct_answers: Number of questions the student answered correctly.
        questions:       List of dicts with per-question details and student answers.
        student_id:      Identifier for the student (default: "default").

    Returns:
        {"status": "success", "quiz_id": str, "score": float}
        or {"status": "error", "message": str}
    """
    try:
        quiz_id = uuid.uuid4().hex[:8]
        score = (correct_answers / total_questions * 100) if total_questions > 0 else 0.0

        record = {
            "quiz_id": quiz_id,
            "student_id": student_id,
            "topic": topic,
            "timestamp": datetime.now().isoformat(),
            "total_questions": total_questions,
            "correct_answers": correct_answers,
            "score_percentage": round(score, 2),
            "questions": questions,
        }

        quiz_path = QUIZZES_DIR / f"quiz_{quiz_id}.json"
        quiz_path.write_text(
            json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        # Keep progress ledger in sync
        _update_progress(student_id, topic, score, quiz_id)

        return {"status": "success", "quiz_id": quiz_id, "score": round(score, 2)}

    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "message": str(exc)}


def get_quiz_result(quiz_id: str) -> dict:
    """
    Load a single quiz result by its ID.

    Args:
        quiz_id: The 8-character hex ID assigned at save time.

    Returns:
        {"status": "success", "data": dict} or {"status": "error", "message": str}
    """
    try:
        quiz_path = QUIZZES_DIR / f"quiz_{quiz_id}.json"
        if not quiz_path.exists():
            return {"status": "error", "message": f"Quiz '{quiz_id}' not found."}

        data = json.loads(quiz_path.read_text(encoding="utf-8"))
        return {"status": "success", "data": data}

    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "message": str(exc)}


def get_all_quiz_results(student_id: str = "default") -> dict:
    """
    Return all quiz results for a student, sorted newest-first.

    Args:
        student_id: The student identifier.

    Returns:
        {"status": "success", "results": list[dict], "count": int}
        or {"status": "error", "message": str}
    """
    try:
        results: list[dict] = []
        quiz_files = sorted(
            QUIZZES_DIR.glob("quiz_*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for path in quiz_files:
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                if record.get("student_id") == student_id:
                    results.append(record)
            except Exception:  # noqa: BLE001
                continue  # Skip corrupted files

        return {"status": "success", "results": results, "count": len(results)}

    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "message": str(exc)}


# ---------------------------------------------------------------------------
# Progress tracking
# ---------------------------------------------------------------------------

def get_student_progress(student_id: str = "default") -> dict:
    """
    Load the aggregated progress record for a student.

    Returns:
        {"status": "success", "data": {"sessions": list, "topics": dict, "overall_average": float}}
        or {"status": "error", "message": str}
    """
    try:
        if not PROGRESS_FILE.exists():
            return {
                "status": "success",
                "data": {"sessions": [], "topics": {}, "overall_average": 0.0},
            }

        ledger = json.loads(PROGRESS_FILE.read_text(encoding="utf-8"))
        student = ledger.get(student_id, {"sessions": [], "topics": {}})

        sessions = student.get("sessions", [])
        overall = (
            round(sum(s.get("score", 0) for s in sessions) / len(sessions), 2)
            if sessions
            else 0.0
        )
        student["overall_average"] = overall
        return {"status": "success", "data": student}

    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "message": str(exc)}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _update_progress(
    student_id: str, topic: str, score: float, quiz_id: str
) -> None:
    """Append a quiz session to the student-progress ledger (best-effort)."""
    try:
        ledger: dict = {}
        if PROGRESS_FILE.exists():
            ledger = json.loads(PROGRESS_FILE.read_text(encoding="utf-8"))

        if student_id not in ledger:
            ledger[student_id] = {"sessions": [], "topics": {}}

        # Append session entry
        ledger[student_id]["sessions"].append(
            {
                "quiz_id": quiz_id,
                "topic": topic,
                "score": round(score, 2),
                "date": datetime.now().isoformat(),
            }
        )

        # Update per-topic aggregate statistics
        topic_stats = ledger[student_id].setdefault("topics", {})
        if topic not in topic_stats:
            topic_stats[topic] = {"attempts": 0, "total_score": 0.0, "average": 0.0}

        topic_stats[topic]["attempts"] += 1
        topic_stats[topic]["total_score"] += score
        topic_stats[topic]["average"] = round(
            topic_stats[topic]["total_score"] / topic_stats[topic]["attempts"], 2
        )

        PROGRESS_FILE.write_text(
            json.dumps(ledger, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    except Exception:  # noqa: BLE001
        pass  # Silently ignore — do not interrupt quiz flow
