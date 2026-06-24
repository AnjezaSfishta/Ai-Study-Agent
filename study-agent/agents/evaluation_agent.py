"""
Evaluation Agent
================
Analyses a student's quiz performance, identifies weak topics, calculates
scores, and generates a personalised learning report with recommendations.
"""

from typing import List

from pydantic import BaseModel, Field
from google.adk.agents import Agent

from config import DEFAULT_MODEL


# ---------------------------------------------------------------------------
# Output schema
# ---------------------------------------------------------------------------

class TopicPerformance(BaseModel):
    """Performance breakdown for a single topic."""

    topic: str = Field(description="Name of the topic.")
    accuracy: float = Field(
        description="Accuracy percentage for this topic (0.0–100.0)."
    )
    attempts: int = Field(description="Number of questions attempted on this topic.")
    status: str = Field(
        description="Status: 'Strong' (≥80%), 'Developing' (60–79%), or 'Needs Improvement' (<60%)."
    )


class ImprovementRecommendation(BaseModel):
    """A single actionable recommendation for the student."""

    area: str = Field(description="The topic or skill area that needs work.")
    suggestion: str = Field(
        description="A specific, actionable suggestion for improving in this area."
    )
    resources: str = Field(
        description="Recommended study resources or strategies (e.g. 'Re-read Chapter 3, make flashcards')."
    )
    priority: str = Field(
        description="Priority level: 'High', 'Medium', or 'Low'."
    )


class EvaluationReport(BaseModel):
    """Comprehensive evaluation report returned by the Evaluation Agent."""

    overall_score: float = Field(
        description="Overall quiz score as a percentage (0.0–100.0)."
    )
    performance_level: str = Field(
        description="Performance tier: 'Excellent' (≥90%), 'Good' (75–89%), "
                    "'Fair' (60–74%), or 'Needs Improvement' (<60%)."
    )
    strengths: List[str] = Field(
        description="Topics or skills where the student performed well."
    )
    weak_areas: List[str] = Field(
        description="Topics or skills that require more focused study."
    )
    topic_performance: List[TopicPerformance] = Field(
        description="Per-topic performance breakdown."
    )
    recommendations: List[ImprovementRecommendation] = Field(
        description="3–5 specific, prioritised improvement recommendations."
    )
    study_plan: str = Field(
        description=(
            "A concise, practical 5–7 day study plan that addresses weak areas "
            "while reinforcing strengths."
        )
    )
    encouragement_message: str = Field(
        description=(
            "A warm, personalised motivational message acknowledging the "
            "student's effort and pointing towards growth."
        )
    )


# ---------------------------------------------------------------------------
# Agent definition
# ---------------------------------------------------------------------------

evaluation_agent = Agent(
    name="evaluation_agent",
    model=DEFAULT_MODEL,
    description=(
        "Evaluates student quiz results and generates a personalised learning "
        "report with strengths, weak areas, and actionable recommendations."
    ),
    instruction="""
You are an expert educational evaluator and learning coach.

Analyse the provided quiz performance data and produce a comprehensive,
constructive evaluation report.

SCORE ANALYSIS:
  • Calculate the overall percentage score.
  • Assign a performance tier:
      - Excellent      ≥ 90%
      - Good           75–89%
      - Fair           60–74%
      - Needs Improvement < 60%

TOPIC ANALYSIS:
  • For each topic, compute accuracy and assign a status:
      - Strong             ≥ 80%
      - Developing         60–79%
      - Needs Improvement  < 60%
  • List topics where the student excelled (strengths).
  • List topics that need more work (weak areas).

RECOMMENDATIONS (3–5 items):
  • Be SPECIFIC and ACTIONABLE — not generic advice.
  • Prioritise: High (critical gaps), Medium (developing areas), Low (polish).
  • Include concrete study resources or strategies.

STUDY PLAN:
  • Create a realistic 5–7 day plan.
  • Allocate more time to weak areas.
  • Include brief daily tasks (e.g. "Day 1: Re-read lecture notes on X, create
    5 flashcards on Y").

ENCOURAGEMENT:
  • Write a warm, personalised message (2–3 sentences).
  • Acknowledge specific strengths before addressing gaps.
  • Be genuinely motivating without being hollow or generic.

Tone: professional, supportive, growth-focused.
""",
    output_schema=EvaluationReport,
    output_key="evaluation",
)
