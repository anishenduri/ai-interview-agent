from typing import Literal
from pydantic import BaseModel, Field


# -------------------- LLM Structured Output Schemas --------------------

class GeneratedQuestion(BaseModel):
    """Schema enforced on the LLM when generating the next interview question."""
    question: str = Field(
        description="A concise, conversational technical interview question."
    )
    topic_focus: str = Field(
        description="The specific skill, resume project, or concept being tested."
    )


class TurnEvaluation(BaseModel):
    """Schema enforced on the LLM when evaluating a single candidate answer."""
    score: int = Field(
        ge=0, le=10,
        description="Score from 0 to 10 for technical accuracy and clarity."
    )
    needs_followup: bool = Field(
        description="True if the answer was vague, incomplete, or warrants a deeper probe."
    )
    rationale: str = Field(
        description="Brief 1-sentence note explaining the score and whether a follow-up is needed."
    )


class FeedbackReport(BaseModel):
    """Schema enforced on the LLM for the final post-interview report."""
    overall_score: int = Field(ge=0, le=100, description="Overall interview score (0-100).")
    confidence_level: str = Field(
        description="Low, Moderate, or High with a short explanation."
    )
    role_fit_score: str = Field(description="Concise rating such as '8/10'.")
    performance_overview: str = Field(
        description="A paragraph summarizing overall interview performance."
    )
    role_fit_analysis: str = Field(
        description="How the candidate's answers align with the target job role."
    )
    strengths: list[str] = Field(min_length=2, max_length=5)
    improvement_areas: list[str] = Field(min_length=2, max_length=5)
    focus_topics: list[str] = Field(min_length=2, max_length=5)


# -------------------- REST API Request / Response Models --------------------

class SubmitAnswerRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=100)
    answer: str = Field(min_length=1, max_length=12000)


class FeedbackRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=100)


class StartInterviewResponse(BaseModel):
    success: bool = True
    session_id: str
    question: str
    question_number: int
    total_questions: int


class SubmitAnswerResponse(BaseModel):
    success: bool = True
    completed: bool
    interview_completed: bool = False
    question: str | None = None
    question_number: int
    total_questions: int
    is_followup: bool = False


class FeedbackResponse(BaseModel):
    success: bool = True
    feedback: FeedbackReport