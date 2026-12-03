import logging
import uuid
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.core.config import get_settings
from app.core.schemas import (
    FeedbackRequest,
    FeedbackResponse,
    StartInterviewResponse,
    SubmitAnswerRequest,
    SubmitAnswerResponse,
)
from app.graph.interview_graph import SESSION_VECTORSTORES, interview_graph
from app.services.rag_service import build_session_vectorstore, extract_text_from_bytes

logger = logging.getLogger("ai_interview_agent.api")
router = APIRouter(prefix="/api", tags=["Interview"])


@router.get("/health")
async def health_check():
    settings = get_settings()
    return {
        "success": True,
        "server": "running",
        "provider": settings.llm_provider,
        "gemini_configured": bool(settings.google_api_key),
        "huggingface_configured": bool(settings.huggingfacehub_api_token),
        "openai_configured": bool(settings.openai_api_key),
    }


@router.post("/start-interview", response_model=StartInterviewResponse)
async def start_interview(
    subject: str = Form(..., min_length=1, max_length=120),
    job_role: str = Form(..., min_length=1, max_length=120),
    difficulty: str = Form("Moderate", max_length=30),
    num_questions: int = Form(5),
    resume: UploadFile | None = File(None),
    job_description: UploadFile | None = File(None),
):
    settings = get_settings()
    total_questions = max(1, min(num_questions, settings.max_questions))

    try:
        resume_text = ""
        if resume and resume.filename:
            raw_resume = await resume.read()
            resume_text = extract_text_from_bytes(resume.filename, raw_resume)

        jd_text = ""
        if job_description and job_description.filename:
            raw_jd = await job_description.read()
            jd_text = extract_text_from_bytes(job_description.filename, raw_jd)

        session_id = str(uuid.uuid4())

        # Build session-scoped FAISS vectorstore for semantic RAG retrieval
        vectorstore = build_session_vectorstore(resume_text=resume_text, jd_text=jd_text)
        if vectorstore is not None:
            SESSION_VECTORSTORES[session_id] = vectorstore

        initial_state = {
            "session_id": session_id,
            "subject": subject.strip(),
            "job_role": job_role.strip(),
            "difficulty": difficulty.strip() or "Moderate",
            "total_questions": total_questions,
            "question_number": 1,
            "followup_count": 0,
            "is_followup": False,
            "current_question": "",
            "latest_answer": "",
            "history": [],
            "completed": False,
            "feedback": None,
        }

        config = {"configurable": {"thread_id": session_id}}
        state = await interview_graph.ainvoke(initial_state, config=config)

        return StartInterviewResponse(
            session_id=session_id,
            question=state["current_question"],
            question_number=state["question_number"],
            total_questions=state["total_questions"],
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to start interview session")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/submit-answer", response_model=SubmitAnswerResponse)
async def submit_answer(payload: SubmitAnswerRequest):
    config = {"configurable": {"thread_id": payload.session_id}}

    snapshot = await interview_graph.aget_state(config)
    if not snapshot or not snapshot.values:
        raise HTTPException(
            status_code=404,
            detail="Interview session not found. Please start a new interview.",
        )

    current_state = snapshot.values
    if current_state.get("completed"):
        raise HTTPException(
            status_code=400, detail="This interview has already been completed."
        )

    try:
        # Inject candidate's answer into the paused LangGraph checkpoint and resume execution
        await interview_graph.aupdate_state(
            config,
            {"latest_answer": payload.answer.strip()},
        )
        updated_state = await interview_graph.ainvoke(None, config=config)

        is_completed = bool(updated_state.get("completed"))
        if is_completed:
            # Free session vectorstore memory once the interview finishes
            SESSION_VECTORSTORES.pop(payload.session_id, None)

        return SubmitAnswerResponse(
            completed=is_completed,
            interview_completed=is_completed,
            question=None if is_completed else updated_state.get("current_question"),
            question_number=updated_state["question_number"],
            total_questions=updated_state["total_questions"],
            is_followup=bool(updated_state.get("is_followup")),
        )
    except Exception as exc:
        logger.exception("Error processing candidate answer")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/get-feedback", response_model=FeedbackResponse)
async def get_feedback(payload: FeedbackRequest):
    config = {"configurable": {"thread_id": payload.session_id}}
    snapshot = await interview_graph.aget_state(config)

    if not snapshot or not snapshot.values:
        raise HTTPException(status_code=404, detail="Interview session not found.")

    state = snapshot.values
    if not state.get("completed") or not state.get("feedback"):
        raise HTTPException(
            status_code=400,
            detail="Complete all interview questions before requesting feedback.",
        )

    return FeedbackResponse(feedback=state["feedback"])