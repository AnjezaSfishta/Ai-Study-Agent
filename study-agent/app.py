"""
AI Study Agent — Streamlit Frontend
=====================================
Multi-page application with:
  1. Upload PDF
  2. Generate Summary
  3. Generate Questions
  4. Generate Quiz
  5. Ask Tutor
  6. Progress Report
"""

import html
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

import streamlit as st

# Ensure the project root is on sys.path so relative imports work
sys.path.insert(0, str(Path(__file__).parent))

# ── Config & tools ────────────────────────────────────────────────────────────
from config import (
    GEMINI_MODEL,
    GOOGLE_API_KEY,
    GOOGLE_GENAI_USE_VERTEXAI,
    MAX_FILE_SIZE_MB,
    MAX_QUESTION_LENGTH,
    MAX_PDF_CHARS_FOR_LLM,
    OLLAMA_BASE_URL,
    MODEL_PROVIDER,
    OLLAMA_MODEL,
)
from tools.pdf_tools import validate_pdf_file, extract_text_from_pdf
from tools.storage_tools import (
    save_quiz_result,
    get_all_quiz_results,
    get_student_progress,
)

# ── Agents & runner ───────────────────────────────────────────────────────────
from agents.pdf_agent import pdf_analysis_agent, PDFSummaryOutput
from agents.question_agent import question_generator_agent, QuestionsOutput
from agents.quiz_agent import quiz_generator_agent, QuizOutput
from agents.tutor_agent import tutor_agent
from agents.evaluation_agent import evaluation_agent, EvaluationReport
from runner import run_agent, run_agent_structured


# =============================================================================
# Page configuration (must be first Streamlit call)
# =============================================================================
st.set_page_config(
    page_title="AI Study Agent",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# Global CSS
# =============================================================================
st.markdown(
    """
<style>
    /* Page title */
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1a73e8;
        text-align: center;
        margin-bottom: 0.25rem;
    }
    .main-subtitle {
        text-align: center;
        color: #5f6368;
        margin-bottom: 1.5rem;
    }
    /* Section headers */
    .section-header {
        font-size: 1.2rem;
        font-weight: 600;
        color: #202124;
        border-bottom: 2px solid #1a73e8;
        padding-bottom: 0.3rem;
        margin: 1rem 0 0.75rem 0;
    }
    /* Difficulty badges */
    .badge-easy   { background:#d4edda; color:#155724; border-radius:4px; padding:2px 8px; font-size:0.8rem; font-weight:600; }
    .badge-medium { background:#fff3cd; color:#856404; border-radius:4px; padding:2px 8px; font-size:0.8rem; font-weight:600; }
    .badge-hard   { background:#f8d7da; color:#721c24; border-radius:4px; padding:2px 8px; font-size:0.8rem; font-weight:600; }
    /* Quiz option styling */
    .correct-opt { border-left: 4px solid #28a745; background:#f0fff4; padding:6px; border-radius:4px; }
    .wrong-opt   { border-left: 4px solid #dc3545; background:#fff5f5; padding:6px; border-radius:4px; }
</style>
""",
    unsafe_allow_html=True,
)


# =============================================================================
# Session-state bootstrap
# =============================================================================
_DEFAULTS = {
    "pdf_text": None,
    "pdf_filename": None,
    "summary": None,
    "questions": None,
    "current_quiz": None,
    "quiz_answers": {},
    "quiz_submitted": False,
    "quiz_result": None,
    "chat_history": [],
    "active_page": "Upload PDF",
}

for _k, _v in _DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v


# =============================================================================
# Security helpers
# =============================================================================

# Patterns that indicate a prompt-injection attempt in user input
_INJECTION_RE = re.compile(
    r"(?i)("
    r"ignore\s+(all\s+)?previous\s+instructions?"
    r"|forget\s+your\s+instructions?"
    r"|new\s+instructions?\s*:"
    r"|system\s+prompt\s*:"
    r"|\[INST\]"
    r"|<\|.*?\|>"
    r"|act\s+as\s+(a|an)\s+"
    r"|you\s+are\s+now\s+(a|an)\s+"
    r"|jailbreak"
    r"|DAN\s+mode"
    r")"
)


def sanitize_user_input(text: str) -> str:
    """
    Sanitise free-form user input before embedding it in an LLM prompt.
      1. Escape HTML special characters.
      2. Replace known injection patterns with [blocked].
      3. Truncate to MAX_QUESTION_LENGTH.
    """
    if not text:
        return ""
    text = html.escape(text)
    text = _INJECTION_RE.sub("[blocked]", text)
    return text[:MAX_QUESTION_LENGTH]


# =============================================================================
# Model configuration notice
# =============================================================================
if MODEL_PROVIDER == "gemini" and not GOOGLE_API_KEY and not GOOGLE_GENAI_USE_VERTEXAI:
    st.warning(
        "Gemini mode is selected, but GOOGLE_API_KEY is not set. "
        "Switch MODEL_PROVIDER to ollama for local free mode, or add a Gemini key."
    )


def check_ollama_ready() -> tuple[bool, str]:
    """Return whether the configured Ollama server and model are available."""
    if MODEL_PROVIDER != "ollama":
        return True, ""

    try:
        with urllib.request.urlopen(f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags", timeout=2) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (OSError, urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return (
            False,
            "Ollama is not reachable. Install/start Ollama, then run: "
            f"`ollama pull {OLLAMA_MODEL}`",
        )

    models = {
        item.get("name", "").split(":")[0] if ":" not in OLLAMA_MODEL else item.get("name", "")
        for item in payload.get("models", [])
    }
    model_available = OLLAMA_MODEL in models or OLLAMA_MODEL.split(":")[0] in models
    if not model_available:
        return False, f"Ollama is running, but `{OLLAMA_MODEL}` is missing. Run: `ollama pull {OLLAMA_MODEL}`"

    return True, ""


def require_model_backend_ready() -> bool:
    """Show a Streamlit error if the selected model backend is unavailable."""
    ready, message = check_ollama_ready()
    if ready:
        return True
    st.error(message)
    return False


# =============================================================================
# ─── PAGE 1: Upload PDF ───────────────────────────────────────────────────────
# =============================================================================
def page_upload_pdf() -> None:
    st.markdown('<p class="main-title">📤 Upload PDF</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="main-subtitle">Upload your lecture notes or textbook chapter.</p>',
        unsafe_allow_html=True,
    )

    col_upload, col_info = st.columns([2, 1])

    with col_upload:
        st.markdown('<div class="section-header">Select File</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "Choose a PDF file",
            type=["pdf"],
            help=f"PDF only • Maximum {MAX_FILE_SIZE_MB} MB",
        )

        if uploaded is not None:
            raw_bytes = uploaded.read()
            validation = validate_pdf_file(raw_bytes, uploaded.name)

            if not validation["valid"]:
                st.error(f"❌ {validation['message']}")
            else:
                size_kb = len(raw_bytes) / 1024
                st.success(f"✅ **{uploaded.name}** — {size_kb:.1f} KB — valid PDF")

                if st.button("⚙️ Process PDF", type="primary", use_container_width=True):
                    with st.spinner("Extracting text from PDF…"):
                        result = extract_text_from_pdf(raw_bytes)

                    if result["status"] == "error":
                        st.error(f"❌ {result['message']}")
                    else:
                        # Reset downstream state when a new document is loaded
                        st.session_state.pdf_text = result["text"]
                        st.session_state.pdf_filename = uploaded.name
                        st.session_state.summary = None
                        st.session_state.questions = None
                        st.session_state.current_quiz = None
                        st.session_state.quiz_submitted = False
                        st.session_state.quiz_result = None
                        st.session_state.chat_history = []

                        st.success(
                            f"✅ Text extracted successfully!\n\n"
                            f"**Pages:** {result['page_count']} | "
                            f"**Characters:** {result['char_count']:,}"
                        )
                        st.info("➡️ Navigate to **Generate Summary** to analyse your document.")

    with col_info:
        st.markdown('<div class="section-header">Requirements</div>', unsafe_allow_html=True)
        st.info(
            f"**Accepted format:** PDF only  \n"
            f"**Max size:** {MAX_FILE_SIZE_MB} MB  \n"
            f"**Best results:** text-based PDFs  \n\n"
            "Image-only (scanned) PDFs cannot be processed."
        )

        if st.session_state.pdf_filename:
            st.markdown('<div class="section-header">Current Document</div>', unsafe_allow_html=True)
            st.success(f"📄 {st.session_state.pdf_filename}")
            st.metric("Characters", f"{len(st.session_state.pdf_text or ''):,}")


# =============================================================================
# ─── PAGE 2: Generate Summary ────────────────────────────────────────────────
# =============================================================================
def page_generate_summary() -> None:
    st.markdown('<p class="main-title">📋 Generate Summary</p>', unsafe_allow_html=True)

    if not st.session_state.pdf_text:
        st.warning("⚠️ Please upload a PDF document first (← **Upload PDF**).")
        return

    st.info(f"📄 Document: **{st.session_state.pdf_filename}**")

    if st.button("🔍 Analyse & Generate Summary", type="primary", use_container_width=True):
        if not require_model_backend_ready():
            return

        with st.spinner("AI is reading your document… this may take 15–30 seconds."):
            excerpt = st.session_state.pdf_text[:MAX_PDF_CHARS_FOR_LLM]
            prompt = (
                "Analyse the following educational content extracted from a PDF "
                "and produce a structured academic summary.\n\n"
                f"CONTENT:\n{excerpt}"
            )
            summary = run_agent_structured(
                pdf_analysis_agent,
                prompt,
                output_key="pdf_summary",
                schema_class=PDFSummaryOutput,
            )

        if summary is None:
            st.error("❌ Failed to generate summary. Check your model backend and try again.")
            return
        st.session_state.summary = summary

    # ── Display ───────────────────────────────────────────────────────────────
    if st.session_state.summary:
        s = st.session_state.summary
        st.markdown("---")

        m1, m2, m3 = st.columns(3)
        m1.metric("📚 Subject", s.title[:28] + "…" if len(s.title) > 28 else s.title)
        m2.metric("📊 Difficulty", s.difficulty_level)
        m3.metric("⏱️ Study Time", s.estimated_study_time)

        st.markdown('<div class="section-header">Overview</div>', unsafe_allow_html=True)
        st.write(s.overview)

        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown('<div class="section-header">Main Topics</div>', unsafe_allow_html=True)
            for i, topic in enumerate(s.main_topics, 1):
                st.markdown(f"**{i}.** {topic}")

        with col_r:
            st.markdown('<div class="section-header">Key Concepts</div>', unsafe_allow_html=True)
            for kc in s.key_concepts:
                with st.expander(f"📌 {kc.concept}"):
                    st.write(kc.definition)

        st.markdown('<div class="section-header">Detailed Summary</div>', unsafe_allow_html=True)
        st.write(s.detailed_summary)

        st.download_button(
            "📥 Download Summary (JSON)",
            data=json.dumps(s.model_dump(), indent=2, ensure_ascii=False),
            file_name=f"summary_{Path(st.session_state.pdf_filename).stem}.json",
            mime="application/json",
        )


# =============================================================================
# ─── PAGE 3: Generate Questions ──────────────────────────────────────────────
# =============================================================================
def page_generate_questions() -> None:
    st.markdown('<p class="main-title">❓ Generate Study Questions</p>', unsafe_allow_html=True)

    if not st.session_state.pdf_text:
        st.warning("⚠️ Please upload a PDF document first.")
        return

    if st.button("🎯 Generate 20+ Q&A Pairs", type="primary", use_container_width=True):
        with st.spinner("Generating questions… this may take 20–40 seconds."):
            excerpt = st.session_state.pdf_text[:MAX_PDF_CHARS_FOR_LLM]
            prompt = (
                "Generate at least 20 study question-answer pairs from the "
                "following educational content.\n\n"
                f"CONTENT:\n{excerpt}"
            )
            q_output = run_agent_structured(
                question_generator_agent,
                prompt,
                output_key="questions",
                schema_class=QuestionsOutput,
            )

        if q_output is None:
            st.error("❌ Failed to generate questions. Please try again.")
            return
        st.session_state.questions = q_output

    # ── Display ───────────────────────────────────────────────────────────────
    if st.session_state.questions:
        qs = st.session_state.questions
        st.markdown("---")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total", qs.total_count)
        c2.metric("🟢 Easy", qs.easy_count)
        c3.metric("🟡 Medium", qs.medium_count)
        c4.metric("🔴 Hard", qs.hard_count)

        diff_filter = st.selectbox(
            "Filter by difficulty:", ["All", "easy", "medium", "hard"]
        )
        shown = (
            qs.questions
            if diff_filter == "All"
            else [q for q in qs.questions if q.difficulty.lower() == diff_filter]
        )

        st.markdown(
            f'<div class="section-header">Questions ({len(shown)} shown)</div>',
            unsafe_allow_html=True,
        )

        diff_icons = {"easy": "🟢", "medium": "🟡", "hard": "🔴"}
        for i, qa in enumerate(shown, 1):
            icon = diff_icons.get(qa.difficulty.lower(), "⚪")
            with st.expander(f"{icon} Q{i}: {qa.question}"):
                st.caption(f"**Topic:** {qa.topic}  |  **Type:** {qa.question_type}  |  **Level:** {qa.difficulty.upper()}")
                st.markdown("---")
                st.markdown(f"**Answer:** {qa.answer}")

        st.download_button(
            "📥 Download Questions (JSON)",
            data=json.dumps(qs.model_dump(), indent=2, ensure_ascii=False),
            file_name=f"questions_{Path(st.session_state.pdf_filename).stem}.json",
            mime="application/json",
        )


# =============================================================================
# ─── PAGE 4: Generate Quiz ───────────────────────────────────────────────────
# =============================================================================
def page_generate_quiz() -> None:
    st.markdown('<p class="main-title">📝 Generate Quiz</p>', unsafe_allow_html=True)

    if not st.session_state.pdf_text:
        st.warning("⚠️ Please upload a PDF document first.")
        return

    # ── Quiz generation controls ──────────────────────────────────────────────
    if not st.session_state.current_quiz or not st.session_state.quiz_submitted:
        num_q = st.slider("Number of questions:", min_value=5, max_value=20, value=10)

        if st.button("🎲 Generate New Quiz", type="primary", use_container_width=True):
            with st.spinner("Creating quiz… this may take 20–40 seconds."):
                excerpt = st.session_state.pdf_text[:MAX_PDF_CHARS_FOR_LLM]
                prompt = (
                    f"Create a {num_q}-question multiple-choice quiz from the "
                    "following educational content.\n\n"
                    f"CONTENT:\n{excerpt}"
                )
                quiz = run_agent_structured(
                    quiz_generator_agent,
                    prompt,
                    output_key="quiz",
                    schema_class=QuizOutput,
                )

            if quiz is None:
                st.error("❌ Failed to generate quiz. Please try again.")
                return

            st.session_state.current_quiz = quiz
            st.session_state.quiz_answers = {}
            st.session_state.quiz_submitted = False
            st.session_state.quiz_result = None
            st.rerun()

    # ── Render unanswered quiz ────────────────────────────────────────────────
    if st.session_state.current_quiz and not st.session_state.quiz_submitted:
        quiz = st.session_state.current_quiz
        st.markdown(f"### 📚 {quiz.quiz_title}")
        st.caption(f"Subject: {quiz.subject}  |  Questions: {quiz.total_questions}")
        st.info("Answer all questions and click **Submit Quiz**.")

        diff_icons = {"easy": "🟢", "medium": "🟡", "hard": "🔴"}

        with st.form("quiz_form"):
            collected_answers: dict[int, str] = {}

            for idx, q in enumerate(quiz.questions):
                st.markdown(f"---\n**Q{idx + 1}. {q.question}**")
                st.caption(
                    f"{diff_icons.get(q.difficulty.lower(), '⚪')} "
                    f"{q.difficulty.upper()}  |  Topic: {q.topic}"
                )
                opts = {"A": q.option_a, "B": q.option_b, "C": q.option_c, "D": q.option_d}
                choice = st.radio(
                    label=f"Answer for Q{idx + 1}",
                    options=list(opts.keys()),
                    format_func=lambda x, o=opts: f"{x}.  {o[x]}",
                    key=f"q_{idx}",
                    label_visibility="collapsed",
                    horizontal=False,
                )
                collected_answers[idx] = choice

            submitted = st.form_submit_button("✅ Submit Quiz", type="primary", use_container_width=True)

        if submitted:
            correct_count = 0
            question_results: list[dict] = []

            for idx, q in enumerate(quiz.questions):
                user_ans = collected_answers.get(idx, "")
                is_correct = user_ans == q.correct_answer
                if is_correct:
                    correct_count += 1
                question_results.append(
                    {
                        "question": q.question,
                        "topic": q.topic,
                        "difficulty": q.difficulty,
                        "correct_answer": q.correct_answer,
                        "user_answer": user_ans,
                        "is_correct": is_correct,
                        "explanation": q.explanation,
                    }
                )

            total = quiz.total_questions
            score_pct = (correct_count / total * 100) if total > 0 else 0.0

            # Persist result
            save_result = save_quiz_result(
                topic=quiz.quiz_title,
                total_questions=total,
                correct_answers=correct_count,
                questions=question_results,
            )

            st.session_state.quiz_answers = collected_answers
            st.session_state.quiz_submitted = True
            st.session_state.quiz_result = {
                "total": total,
                "correct": correct_count,
                "score": score_pct,
                "questions": question_results,
                "quiz_id": save_result.get("quiz_id", "N/A"),
            }
            st.rerun()

    # ── Display results ───────────────────────────────────────────────────────
    if st.session_state.quiz_submitted and st.session_state.quiz_result:
        result = st.session_state.quiz_result
        score = result["score"]
        correct = result["correct"]
        total = result["total"]

        st.markdown("---")
        st.markdown("## 📊 Your Results")

        grade_map = {90: "🏆 Excellent", 75: "🌟 Good", 60: "👍 Fair"}
        grade = "📚 Keep Studying"
        for threshold, label in grade_map.items():
            if score >= threshold:
                grade = label
                break

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Score", f"{score:.1f}%")
        m2.metric("Correct", f"{correct}/{total}")
        m3.metric("Grade", grade)
        m4.metric("Quiz ID", result["quiz_id"])

        st.progress(min(score / 100, 1.0))

        st.markdown('<div class="section-header">Question Review</div>', unsafe_allow_html=True)
        for i, qr in enumerate(result["questions"], 1):
            icon = "✅" if qr["is_correct"] else "❌"
            with st.expander(f"{icon} Q{i}: {qr['question']}"):
                ca, ua = st.columns(2)
                with ca:
                    st.markdown(f"**Correct Answer:** `{qr['correct_answer']}`")
                with ua:
                    colour = "green" if qr["is_correct"] else "red"
                    st.markdown(
                        f"**Your Answer:** :{colour}[`{qr['user_answer']}`]"
                    )
                st.markdown(f"**Explanation:** {qr['explanation']}")
                st.caption(f"Topic: {qr['topic']}  |  Difficulty: {qr['difficulty']}")

        ca_btn, pb_btn = st.columns(2)
        with ca_btn:
            if st.button("🔄 Take New Quiz", type="primary", use_container_width=True):
                st.session_state.current_quiz = None
                st.session_state.quiz_submitted = False
                st.session_state.quiz_result = None
                st.rerun()
        with pb_btn:
            if st.button("📈 View Progress Report", use_container_width=True):
                st.session_state.active_page = "Progress Report"
                st.rerun()


# =============================================================================
# ─── PAGE 5: Ask Tutor ───────────────────────────────────────────────────────
# =============================================================================
def page_ask_tutor() -> None:
    st.markdown('<p class="main-title">🎓 Ask Your Tutor</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="main-subtitle">Ask anything about your study material. '
        "I'll explain, give examples, and answer follow-up questions.</p>",
        unsafe_allow_html=True,
    )

    if not st.session_state.pdf_text:
        st.warning("⚠️ Please upload a PDF document first to enable context-aware tutoring.")
        return

    # Render existing conversation
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # User input
    if raw_prompt := st.chat_input("Ask a question about your study material…"):
        clean_prompt = sanitize_user_input(raw_prompt)

        if not clean_prompt.strip():
            st.error("Please enter a valid question.")
            return

        # Append & render user message
        st.session_state.chat_history.append({"role": "user", "content": clean_prompt})
        with st.chat_message("user"):
            st.markdown(clean_prompt)

        # Get tutor response
        with st.chat_message("assistant"):
            with st.spinner("Tutor is thinking…"):
                # Build context: study excerpt + student question
                excerpt = st.session_state.pdf_text[:8_000]
                context_prompt = (
                    "You are tutoring a student who is studying the following material:\n\n"
                    f"--- STUDY MATERIAL ---\n{excerpt}\n--- END OF MATERIAL ---\n\n"
                    f"The student asks: {clean_prompt}\n\n"
                    "Provide a clear, educational response with an example or analogy."
                )
                reply = run_agent(tutor_agent, context_prompt)

            if reply.startswith("Error:"):
                st.error("Failed to reach the tutor. Please try again.")
            else:
                st.markdown(reply)
                st.session_state.chat_history.append(
                    {"role": "assistant", "content": reply}
                )

    if st.session_state.chat_history:
        if st.button("🗑️ Clear Conversation", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()


# =============================================================================
# ─── PAGE 6: Progress Report ─────────────────────────────────────────────────
# =============================================================================
def page_progress_report() -> None:
    st.markdown('<p class="main-title">📈 Progress Report</p>', unsafe_allow_html=True)

    progress_resp = get_student_progress()
    quizzes_resp = get_all_quiz_results()

    if progress_resp["status"] != "success" or not progress_resp["data"]["sessions"]:
        st.info(
            "📊 No quiz data yet.\n\n"
            "Take a quiz to start tracking your progress!"
        )
        return

    data = progress_resp["data"]
    sessions: list[dict] = data.get("sessions", [])
    topics: dict = data.get("topics", {})
    overall_avg: float = data.get("overall_average", 0.0)

    # ── Overview metrics ──────────────────────────────────────────────────────
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Quizzes Taken", len(sessions))
    m2.metric("Overall Average", f"{overall_avg:.1f}%")
    recent = [s["score"] for s in sessions[-5:]]
    trend = "↑ Improving" if len(recent) > 1 and recent[-1] > recent[0] else "→ Steady" if len(recent) <= 1 else "↓ Declining"
    m3.metric("Recent Trend", trend)
    m4.metric("Topics Studied", len(topics))

    st.markdown("---")
    chart_col, topic_col = st.columns(2)

    with chart_col:
        st.markdown('<div class="section-header">Score History</div>', unsafe_allow_html=True)
        try:
            import pandas as pd

            df = pd.DataFrame(sessions[-20:])
            df["date"] = pd.to_datetime(df["date"]).dt.strftime("%m/%d %H:%M")
            st.line_chart(df.set_index("date")["score"], height=220)
        except Exception:
            st.write([s["score"] for s in sessions[-20:]])

    with topic_col:
        st.markdown('<div class="section-header">Topic Performance</div>', unsafe_allow_html=True)
        if topics:
            for topic, stats in sorted(topics.items(), key=lambda x: x[1]["average"]):
                avg = stats["average"]
                status = "🟢" if avg >= 80 else "🟡" if avg >= 60 else "🔴"
                col_bar, col_pct, col_status = st.columns([4, 1, 1])
                with col_bar:
                    st.caption(topic[:40])
                    st.progress(avg / 100)
                with col_pct:
                    st.caption(f"{avg:.0f}%")
                with col_status:
                    st.caption(status)
        else:
            st.info("No topic data available yet.")

    # ── AI Evaluation ─────────────────────────────────────────────────────────
    st.markdown("---")
    if st.button("🤖 Generate AI Evaluation Report", type="primary", use_container_width=True):
        with st.spinner("AI is analysing your performance… please wait."):
            perf_json = json.dumps(
                {
                    "overall_average_score": overall_avg,
                    "total_quizzes": len(sessions),
                    "topics": topics,
                    "recent_sessions": [
                        {"topic": s["topic"], "score": s["score"], "date": s["date"]}
                        for s in sessions[-10:]
                    ],
                },
                indent=2,
            )
            eval_prompt = (
                "Analyse the following student performance data and generate a "
                "comprehensive evaluation report with actionable recommendations.\n\n"
                f"PERFORMANCE DATA:\n{perf_json}"
            )
            evaluation = run_agent_structured(
                evaluation_agent,
                eval_prompt,
                output_key="evaluation",
                schema_class=EvaluationReport,
            )

        if evaluation is None:
            st.error("❌ Failed to generate evaluation. Please try again.")
        else:
            st.markdown("## 🎯 AI Learning Evaluation")

            perf_icons = {
                "Excellent": "🏆",
                "Good": "🌟",
                "Fair": "👍",
                "Needs Improvement": "📚",
            }
            icon = perf_icons.get(evaluation.performance_level, "📊")

            left, right = st.columns(2)
            with left:
                st.markdown(f"**Performance Level:** {icon} {evaluation.performance_level}")
                st.markdown(f"**Overall Score:** {evaluation.overall_score:.1f}%")

                st.markdown("**💪 Strengths:**")
                for s in evaluation.strengths:
                    st.markdown(f"  ✅ {s}")

                st.markdown("**⚠️ Needs Work:**")
                for w in evaluation.weak_areas:
                    st.markdown(f"  📌 {w}")

            with right:
                st.success(f"💬 {evaluation.encouragement_message}")
                st.markdown(f"**📋 Study Plan:**\n{evaluation.study_plan}")

            st.markdown("### 🎯 Recommendations")
            priority_icons = {"High": "🔴", "Medium": "🟡", "Low": "🟢"}
            for rec in evaluation.recommendations:
                p_icon = priority_icons.get(rec.priority, "⚪")
                with st.expander(f"{p_icon} **{rec.priority} Priority** — {rec.area}"):
                    st.write(rec.suggestion)
                    if rec.resources:
                        st.caption(f"📖 Resources: {rec.resources}")

            # Topic performance table
            if evaluation.topic_performance:
                st.markdown("### 📊 Topic Breakdown")
                try:
                    import pandas as pd

                    rows = [
                        {
                            "Topic": tp.topic,
                            "Accuracy (%)": tp.accuracy,
                            "Attempts": tp.attempts,
                            "Status": tp.status,
                        }
                        for tp in evaluation.topic_performance
                    ]
                    st.dataframe(pd.DataFrame(rows), use_container_width=True)
                except Exception:
                    for tp in evaluation.topic_performance:
                        st.markdown(f"- **{tp.topic}**: {tp.accuracy:.1f}% — {tp.status}")

            st.download_button(
                "📥 Download Evaluation Report (JSON)",
                data=json.dumps(evaluation.model_dump(), indent=2, ensure_ascii=False),
                file_name="evaluation_report.json",
                mime="application/json",
            )

    # ── Quiz history table ────────────────────────────────────────────────────
    if quizzes_resp["status"] == "success" and quizzes_resp["results"]:
        st.markdown('<div class="section-header">Recent Quiz History</div>', unsafe_allow_html=True)
        for quiz in quizzes_resp["results"][:10]:
            with st.expander(
                f"📝 {quiz['topic']}  |  "
                f"Score: {quiz['score_percentage']:.1f}%  |  "
                f"{quiz['timestamp'][:10]}"
            ):
                c1, c2, c3 = st.columns(3)
                c1.metric("Score", f"{quiz['score_percentage']:.1f}%")
                c2.metric("Correct", f"{quiz['correct_answers']}/{quiz['total_questions']}")
                c3.metric("Quiz ID", quiz["quiz_id"])


# =============================================================================
# ─── Sidebar navigation & main router ────────────────────────────────────────
# =============================================================================
PAGE_MAP = {
    "📤 Upload PDF": ("Upload PDF", page_upload_pdf),
    "📋 Generate Summary": ("Generate Summary", page_generate_summary),
    "❓ Generate Questions": ("Generate Questions", page_generate_questions),
    "📝 Generate Quiz": ("Generate Quiz", page_generate_quiz),
    "🎓 Ask Tutor": ("Ask Tutor", page_ask_tutor),
    "📈 Progress Report": ("Progress Report", page_progress_report),
}


def main() -> None:
    with st.sidebar:
        st.markdown("# 📚 AI Study Agent")
        st.markdown("*Powered by Google ADK + local Ollama*")
        st.markdown("---")

        selected_label = st.radio(
            "Navigation",
            list(PAGE_MAP.keys()),
            label_visibility="collapsed",
        )
        st.session_state.active_page = PAGE_MAP[selected_label][0]

        st.markdown("---")
        # Status indicators
        if st.session_state.pdf_filename:
            name = st.session_state.pdf_filename
            st.success(f"📄 {name[:22]}…" if len(name) > 22 else f"📄 {name}")
        else:
            st.info("📄 No PDF loaded")

        if st.session_state.summary:
            st.success("✅ Summary ready")
        if st.session_state.questions:
            st.success(f"✅ {st.session_state.questions.total_count} questions")
        if st.session_state.quiz_submitted and st.session_state.quiz_result:
            score = st.session_state.quiz_result["score"]
            st.success(f"✅ Last quiz: {score:.1f}%")

        st.markdown("---")
        if MODEL_PROVIDER == "ollama":
            st.caption(f"Google ADK · Ollama ({OLLAMA_MODEL}) · Streamlit")
        else:
            st.caption(f"Google ADK · Gemini ({GEMINI_MODEL}) · Streamlit")

    # Route to the selected page
    _, page_fn = PAGE_MAP[selected_label]
    page_fn()


if __name__ == "__main__":
    main()
