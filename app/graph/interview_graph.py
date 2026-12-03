from typing import Any, TypedDict
from langchain_community.vectorstores import FAISS
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app.core.schemas import FeedbackReport, GeneratedQuestion, TurnEvaluation
from app.services.llm_service import invoke_structured
from app.services.rag_service import retrieve_relevant_context


# Keep session-scoped FAISS vectorstores in memory alongside LangGraph checkpoints
# (FAISS C++ indexes are not JSON-serializable inside MemorySaver)
SESSION_VECTORSTORES: dict[str, FAISS] = {}


class InterviewState(TypedDict):
    session_id: str
    subject: str
    job_role: str
    difficulty: str
    total_questions: int
    question_number: int
    followup_count: int
    is_followup: bool
    current_question: str
    latest_answer: str
    history: list[dict[str, Any]]
    completed: bool
    feedback: dict[str, Any] | None


# -------------------- Graph Nodes --------------------

async def generate_question_node(state: InterviewState) -> dict[str, Any]:
    """Retrieve targeted resume/JD chunks via RAG and generate the next question."""
    vectorstore = SESSION_VECTORSTORES.get(state["session_id"])

    # Build a semantic search query tailored to whether this is a follow-up or a new topic
    if state.get("is_followup") and state.get("latest_answer"):
        rag_query = f"{state['subject']} {state['latest_answer'][:200]}"
    else:
        rag_query = f"{state['subject']} {state['job_role']} projects skills experience"

    retrieved_context = retrieve_relevant_context(vectorstore, rag_query, k=4)

    recent_turns = state.get("history", [])[-5:]
    history_text = "\n".join(
        f"Q{t['question_number']}{' (Follow-up)' if t.get('is_followup') else ''}: {t['question']}\n"
        f"Candidate Answer: {t['answer']}\n"
        f"Interviewer Note: {t.get('rationale', '')}"
        for t in recent_turns
    ) or "No prior questions yet."

    if state.get("is_followup"):
        instruction = (
            "The candidate's previous answer was incomplete or surface-level. "
            "Ask ONE concise, natural follow-up probe digging deeper into their specific answer "
            "or asking for concrete implementation details. Do not move to a brand-new topic yet."
        )
    else:
        instruction = (
            "Ask ONE new, conversational technical interview question tailored to the subject, "
            "target role, difficulty, and retrieved resume/JD context. Avoid repeating prior topics."
        )

    messages = [
        (
            "system",
            "You are Natalie, a realistic, encouraging senior technical interviewer. "
            "Keep questions clear, spoken-friendly, and concise (1-3 sentences). Never give away the answer.",
        ),
        (
            "human",
            f"{instruction}\n\n"
            f"Subject: {state['subject']}\n"
            f"Target Role: {state['job_role']}\n"
            f"Difficulty: {state['difficulty']}\n"
            f"Main Question Progress: {state['question_number']} of {state['total_questions']}\n\n"
            f"Retrieved Candidate & Role Context:\n{retrieved_context}\n\n"
            f"Recent Interview History:\n{history_text}",
        ),
    ]

    result: GeneratedQuestion = await invoke_structured(
        messages, GeneratedQuestion, temperature=0.6
    )
    return {"current_question": result.question}


async def evaluate_answer_node(state: InterviewState) -> dict[str, Any]:
    """Evaluate the candidate's latest answer and decide whether a follow-up probe is warranted."""
    question = state["current_question"]
    answer = state["latest_answer"]

    messages = [
        (
            "system",
            "You are an objective technical interviewer evaluating a candidate's response in real time. "
            "Set needs_followup=True ONLY if the answer is overly brief, vague, or misses key reasoning "
            "and a single follow-up question would meaningfully test their depth.",
        ),
        (
            "human",
            f"Role: {state['job_role']} | Subject: {state['subject']} | Difficulty: {state['difficulty']}\n"
            f"Question asked: {question}\n"
            f"Candidate answer: {answer}",
        ),
    ]

    evaluation: TurnEvaluation = await invoke_structured(
        messages, TurnEvaluation, temperature=0.2
    )

    updated_history = list(state.get("history", []))
    updated_history.append({
        "question_number": state["question_number"],
        "is_followup": state.get("is_followup", False),
        "question": question,
        "answer": answer,
        "score": evaluation.score,
        "rationale": evaluation.rationale,
    })

    # Allow at most 1 follow-up probe per main question so the session stays bounded
    can_followup = evaluation.needs_followup and state.get("followup_count", 0) < 1

    if can_followup:
        return {
            "history": updated_history,
            "followup_count": state.get("followup_count", 0) + 1,
            "is_followup": True,
            "completed": False,
        }

    # Otherwise advance to next main question or mark interview complete
    if state["question_number"] >= state["total_questions"]:
        return {
            "history": updated_history,
            "followup_count": 0,
            "is_followup": False,
            "completed": True,
        }

    return {
        "history": updated_history,
        "question_number": state["question_number"] + 1,
        "followup_count": 0,
        "is_followup": False,
        "completed": False,
    }


async def generate_report_node(state: InterviewState) -> dict[str, Any]:
    """Synthesize the full transcript and per-turn evaluations into a final FeedbackReport."""
    transcript = "\n\n".join(
        f"Turn {idx + 1} (Q{item['question_number']}{' Follow-up' if item.get('is_followup') else ''}): {item['question']}\n"
        f"Candidate Answer: {item['answer']}\n"
        f"Turn Evaluation ({item.get('score', 'N/A')}/10): {item.get('rationale', '')}"
        for idx, item in enumerate(state.get("history", []))
    )

    messages = [
        (
            "system",
            "You are an experienced technical interviewer and career coach. "
            "Produce a fair, specific, evidence-based post-interview evaluation report. "
            "Reference actual answers from the transcript; never fabricate candidate details.",
        ),
        (
            "human",
            f"Subject: {state['subject']}\n"
            f"Target Job Role: {state['job_role']}\n"
            f"Difficulty: {state['difficulty']}\n\n"
            f"Full Interview Transcript:\n{transcript}",
        ),
    ]

    report: FeedbackReport = await invoke_structured(
        messages, FeedbackReport, temperature=0.3
    )
    return {"feedback": report.model_dump()}


# -------------------- Conditional Router & Graph Compilation --------------------

def route_after_evaluation(state: InterviewState) -> str:
    """Route to report generation if completed, otherwise loop back to ask the next/follow-up question."""
    if state.get("completed"):
        return "generate_report"
    return "generate_question"


def build_interview_graph():
    builder = StateGraph(InterviewState)

    builder.add_node("generate_question", generate_question_node)
    builder.add_node("evaluate_answer", evaluate_answer_node)
    builder.add_node("generate_report", generate_report_node)

    builder.add_edge(START, "generate_question")
    builder.add_edge("generate_question", "evaluate_answer")
    builder.add_conditional_edges(
        "evaluate_answer",
        route_after_evaluation,
        {
            "generate_question": "generate_question",
            "generate_report": "generate_report",
        },
    )
    builder.add_edge("generate_report", END)

    checkpointer = MemorySaver()
    # Pause right before evaluate_answer so the candidate can respond to each generated question
    return builder.compile(
        checkpointer=checkpointer,
        interrupt_before=["evaluate_answer"],
    )


interview_graph = build_interview_graph()