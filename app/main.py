from fastapi import Cookie, Depends, FastAPI, File, Form, Header, HTTPException, Response, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
import asyncio
import json
import os
from pathlib import Path
from typing import List, Optional

from . import cache as redis_cache
from . import crud, curriculum_crawler, db, file_reader, gemini, models, openrouter, security

app = FastAPI(title="8th-Grade Study Buddy")
BASE_DIR = Path(__file__).resolve().parents[1]
FRONTEND_DIR = BASE_DIR / "frontend"
ADMIN_API_KEY = os.getenv("ADMIN_API_KEY")
DB_TIMEOUT_SECONDS = 5
MAX_HISTORY_MESSAGES = 24
MAX_HISTORY_CHARS = 12000
MAX_RECENT_EXCHANGE_CHARS = 5000
MAX_STUDENT_TRAIL_CHARS = 3500
MAX_AGGREGATE_CHAT_CHARS = 9000
MAX_DOCUMENT_CONTEXT_CHARS = 3000
MAX_FILE_CONTEXT_CHARS = 50000
MAX_ADMIN_AI_CONTEXT_CHARS = 50000
MAX_HANDOUT_CONTEXT_CHARS = 50000
MAX_OCR_CONTEXT_CHARS = 24000
MAX_OCR_IMAGE_INPUTS = 12
STREAM_HEADERS = {
    "Cache-Control": "no-cache, no-transform",
    "X-Accel-Buffering": "no",
}

# -------------------------------------------------
# Serve frontend
# -------------------------------------------------
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

@app.get("/", response_class=FileResponse)
async def index():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/config")
async def config():
    providers = {
        "gemini": {"label": f"Gemini {gemini.GEMINI_MODEL}", "model": gemini.GEMINI_MODEL},
    }
    if openrouter.is_configured():
        providers["openrouter"] = {
            "label": "Fast",
            "model": openrouter.OPENROUTER_MODEL,
        }
    default_provider = os.getenv("DEFAULT_PROVIDER", "gemini")
    if default_provider not in providers:
        default_provider = "openrouter" if "openrouter" in providers else "gemini"

    return {
        "default_provider": default_provider,
        "providers": providers,
    }

# -------------------------------------------------
# Startup / Shutdown
# -------------------------------------------------
@app.on_event("startup")
async def startup():
    try:
        app.state.pg_pool = await db.get_pool()
        await db.init_schema(app.state.pg_pool)
        app.state.vector_enabled = await db.init_vector_schema(app.state.pg_pool)
    except Exception as exc:
        app.state.pg_pool = None
        app.state.vector_enabled = False
        print(f"Database unavailable; running without saved Q/A/history: {exc}")

    try:
        app.state.redis = await redis_cache.get_client()
    except Exception as exc:
        app.state.redis = None
        print(f"Redis unavailable; running without cache: {exc}")

@app.on_event("shutdown")
async def shutdown():
    pool = getattr(app.state, "pg_pool", None)
    if pool:
        await pool.close()
    await redis_cache.close_client(getattr(app.state, "redis", None))


def require_pool():
    pool = getattr(app.state, "pg_pool", None)
    if not pool:
        raise HTTPException(status_code=503, detail="Database is unavailable")
    return pool


async def require_user(sb_session: Optional[str] = Cookie(None)):
    pool = require_pool()
    user_id = security.read_session_token(sb_session)
    if not user_id:
        raise HTTPException(status_code=401, detail="Please log in")

    user = await crud.get_user_by_id(pool, user_id)
    if not user:
        raise HTTPException(status_code=401, detail="Please log in again")
    if user.get("suspended"):
        raise HTTPException(status_code=403, detail="Your account has been suspended")

    return user


async def require_admin(user=Depends(require_user)):
    if not user["is_admin"]:
        raise HTTPException(status_code=403, detail="Admin access required")
    return user


def topic_allowed_for_user(user, topic) -> bool:
    class_level = user.get("class_level")
    topic_name = topic.get("name") if isinstance(topic, dict) else str(topic or "")
    class_name = f"Class {class_level}"
    return bool(class_level and (topic_name == class_name or topic_name.startswith(f"{class_name} ")))


def filter_topics_for_user(user, topics: List[dict]) -> List[dict]:
    return [topic for topic in topics if topic_allowed_for_user(user, topic)]


async def require_existing_topic_id(pool, topic_name: str, user=None) -> int:
    topic_name = crud.normalize_text(topic_name or "General")
    topic_id = await crud.find_topic_id(pool, topic_name)
    if not topic_id:
        raise HTTPException(status_code=400, detail="Please choose an existing subject")
    if user is not None and not topic_allowed_for_user(user, {"id": topic_id, "name": topic_name}):
        raise HTTPException(status_code=403, detail="This subject is not available for your class")
    return topic_id


async def require_existing_topic(pool, topic_id: int, user=None):
    topic = await crud.get_topic(pool, topic_id)
    if not topic:
        raise HTTPException(status_code=400, detail="Subject not found")
    if user is not None and not topic_allowed_for_user(user, topic):
        raise HTTPException(status_code=403, detail="This subject is not available for your class")
    return topic


def set_session_cookie(response: Response, user_id: int):
    response.set_cookie(
        security.SESSION_COOKIE,
        security.create_session_token(user_id),
        httponly=True,
        samesite="lax",
        max_age=security.SESSION_MAX_AGE_SECONDS,
    )


def stream_headers(session_id: Optional[int] = None):
    headers = dict(STREAM_HEADERS)
    if session_id:
        headers["X-Session-Id"] = str(session_id)
    return headers


def redis_client():
    return getattr(app.state, "redis", None)


def vector_enabled() -> bool:
    return bool(getattr(app.state, "vector_enabled", False))


async def safe_embed(text: str):
    if not vector_enabled() or not openrouter.is_configured():
        return None
    try:
        return await openrouter.embed_text(text, redis_client())
    except Exception as exc:
        print(f"Embedding unavailable; skipping semantic indexing/search: {exc}")
        return None


async def index_qa(pool, qa_id: Optional[int], question: str):
    if not qa_id:
        return
    embedding = await safe_embed(question)
    if embedding:
        await crud.update_qa_embedding(pool, qa_id, embedding)


async def cache_answer(topic_id: int, question: str, answer: str):
    key = redis_cache.make_key("answer", topic_id, "en", crud.normalize_text(question))
    await redis_cache.set_json(redis_client(), key, answer, redis_cache.ANSWER_CACHE_TTL_SECONDS)


async def index_subject_document(pool, document_id: Optional[int], topic_id: int, content: str):
    if not document_id or not vector_enabled() or not openrouter.is_configured():
        return

    chunks = crud.chunk_text(content)
    indexed_chunks = []
    for chunk in chunks:
        indexed_chunks.append((chunk, await safe_embed(chunk)))
    if indexed_chunks:
        await crud.replace_subject_document_chunks(pool, document_id, topic_id, indexed_chunks)


def parse_ai_json_array(text: str) -> List[dict]:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`").strip()
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()

    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start >= 0 and end > start:
        cleaned = cleaned[start : end + 1]

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError("OpenRouter returned text that could not be parsed as Q/A JSON") from exc

    if not isinstance(data, list):
        raise ValueError("OpenRouter response must be a JSON array")

    drafts = []
    for item in data[:10]:
        if not isinstance(item, dict):
            continue
        question = crud.normalize_text(item.get("question") or "")
        answer = (item.get("answer") or "").strip()
        if question and answer:
            drafts.append({"question": question, "answer": answer})
    return drafts


def clean_ocr_transcript(value: str) -> str:
    value = (value or "").strip()
    if value.startswith(("[OpenRouter Error]", "[Gemini Error]")):
        return ""
    value = value.strip("` \n")
    for prefix in ("OCR transcript:", "Transcript:", "Transcription:"):
        if value.lower().startswith(prefix.lower()):
            value = value[len(prefix):].strip()
    no_text_markers = (
        "no readable text",
        "no visible text",
        "cannot read",
        "can't read",
        "unable to read",
    )
    if any(marker in value.lower() for marker in no_text_markers) and len(value) < 120:
        return ""
    return value[:MAX_OCR_CONTEXT_CHARS]


async def ask_gemini_once(prompt: str, image_urls: Optional[List[str]], system: str) -> str:
    parts = []
    async for chunk in gemini.stream_gemini(prompt, image_urls=image_urls, system=system):
        parts.append(chunk)
    return "".join(parts)


async def extract_vision_ocr_context(provider: str, image_urls: Optional[List[str]]) -> str:
    if not image_urls:
        return ""

    images = image_urls[:MAX_OCR_IMAGE_INPUTS]
    system_msg = (
        "You are a careful OCR engine for a student tutoring app. "
        "Your only job is to transcribe visible text from images and scanned PDF pages. "
        "Handle Urdu Nastaliq, Urdu Naskh, Arabic, Roman Urdu, Roman Arabic/Arabizi, English, numbers, formulas, and tables. "
        "Do not translate, summarize, answer, or explain. Preserve the original script and reading order as well as possible."
    )
    prompt = (
        "OCR TASK\n"
        "Transcribe all visible text from the attached image(s).\n"
        "- Preserve Urdu and Arabic in real script; never romanize it.\n"
        "- Keep Arabic/Urdu lines in their natural right-to-left script.\n"
        "- Preserve headings, numbered items, formulas, and table row/column relationships.\n"
        "- For tables or forms, use a compact Markdown table if structure is visible.\n"
        "- Mark uncertain characters or words with [?].\n"
        "- If multiple images/pages are attached, label them Page/Image 1, Page/Image 2, etc.\n"
        "- Return only the OCR transcript, no commentary."
    )

    try:
        if provider == "openrouter" and openrouter.is_configured():
            raw = await openrouter.ask_openrouter(prompt, system=system_msg, image_urls=images)
        elif openrouter.is_configured():
            raw = await openrouter.ask_openrouter(prompt, system=system_msg, image_urls=images)
        else:
            raw = await ask_gemini_once(prompt, images, system_msg)
    except Exception:
        return ""

    transcript = clean_ocr_transcript(raw)
    if not transcript:
        return ""
    return "### OCR transcript from uploaded image/PDF\n" + transcript


async def generate_admin_qa_drafts(
    topic: str,
    title: str,
    content: str,
    image_urls: Optional[List[str]],
    count: int,
) -> List[dict]:
    if not openrouter.is_configured():
        raise HTTPException(status_code=400, detail="OpenRouter is not configured")

    ocr_context = await extract_vision_ocr_context("openrouter", image_urls)
    if ocr_context:
        content = "\n\n".join(part for part in [content, ocr_context] if part)

    count = max(1, min(count, 10))
    system_msg = (
        "You are an expert curriculum assistant for a middle-school study app. "
        "Create accurate, student-friendly knowledge-base Q/A pairs. "
        "When source material is tabular, preserve the important row/column relationships. "
        "Return only valid JSON with no markdown fences or commentary."
    )
    prompt = (
        f"Subject: {topic or 'General'}\n"
        f"Material title: {title or 'Study material'}\n\n"
        f"Create {count} useful Q/A pairs from the material below. "
        "Each answer should be concise but complete. "
        "Return exactly this JSON shape: "
        '[{"question":"...","answer":"..."}]\n\n'
        f"Material:\n{(content or '')[:MAX_ADMIN_AI_CONTEXT_CHARS]}"
    )
    if image_urls:
        prompt += (
            "\n\nAlso read the attached image(s). If an OCR transcript is present above, treat it as the primary "
            "source for Urdu/Arabic text and use the image only to resolve uncertainty."
        )

    raw = await openrouter.ask_openrouter(prompt, system=system_msg, image_urls=image_urls)
    drafts = parse_ai_json_array(raw)
    if not drafts:
        raise HTTPException(status_code=502, detail="OpenRouter did not return usable Q/A drafts")
    return drafts


def build_handout_context(study_context: dict) -> str:
    parts = []

    for document in study_context.get("personal_documents", []):
        content = (document.get("content") or "").strip()
        if content:
            parts.append(
                "PERSONAL STUDY MATERIAL\n"
                f"Title: {document.get('title') or 'Study material'}\n"
                f"{content[:5000]}"
            )

    for document in study_context.get("library_documents", []):
        content = (document.get("content") or "").strip()
        if content:
            parts.append(
                "SUBJECT LIBRARY MATERIAL\n"
                f"Title: {document.get('title') or 'Study material'}\n"
                f"{content[:3500]}"
            )

    for entry in study_context.get("qa", []):
        question = crud.normalize_text(entry.get("question") or "")
        answer = (entry.get("answer") or "").strip()
        if question and answer:
            parts.append(
                "SAVED QUESTION AND ANSWER\n"
                f"Question: {question}\n"
                f"Answer: {answer[:3500]}"
            )

    for session in study_context.get("sessions", []):
        messages = []
        for message in session.get("messages", [])[-18:]:
            role = "Student" if message.get("role") == "user" else "Tutor"
            content = (message.get("content") or "").strip()
            if content:
                messages.append(f"{role}: {content[:2200]}")
        if messages:
            parts.append(
                "CHAT DISCUSSION\n"
                f"Chat title: {session.get('title') or 'Study discussion'}\n"
                + "\n".join(messages)
            )

    return "\n\n---\n\n".join(parts)[:MAX_HANDOUT_CONTEXT_CHARS]


async def generate_student_handout(study_context: dict, language: str = "en") -> str:
    if not openrouter.is_configured():
        raise HTTPException(status_code=400, detail="OpenRouter is not configured")

    topic = study_context["topic"]["name"]
    source_text = build_handout_context(study_context)
    if not source_text.strip():
        raise HTTPException(
            status_code=400,
            detail="No chat, saved Q/A, or study material found for this subject yet",
        )

    counts = {
        "chat_sessions": len(study_context.get("sessions", [])),
        "saved_qa": len(study_context.get("qa", [])),
        "personal_materials": len(study_context.get("personal_documents", [])),
        "library_materials": len(study_context.get("library_documents", [])),
    }
    system_msg = (
        "You are an expert exam-preparation teacher. "
        f"{language_instruction(language)} "
        "Convert a student's own chats, saved Q/A, and study materials into a polished handout. "
        "Keep it accurate, exam-focused, student-friendly, and beautifully structured in Markdown. "
        "Use tables for comparisons, formulas, datasets, timelines, or classifications. "
        "Use fenced code blocks for programming or command examples. "
        "Use LaTeX display math with $$...$$ for calculations and formulas. "
        "Include practical work, worked examples, checklists, and common mistakes when relevant. "
        "Do not invent facts that are not supported by the source; if a section has limited evidence, say so briefly."
    )
    prompt = (
        f"Subject: {topic}\n"
        f"Source counts: {json.dumps(counts)}\n\n"
        "Create an exam-ready student handout from the source below.\n\n"
        "Required Markdown structure:\n"
        f"# {topic} Exam Handout\n"
        "## Learning Snapshot\n"
        "A compact table summarizing what the student studied, discussed, and stored.\n"
        "## Study Map\n"
        "A presentable text-based concept map using bullets or a table.\n"
        "## Core Notes\n"
        "Clear revision notes organized by subtopic.\n"
        "## Worked Examples and Practical Work\n"
        "Include calculations, code blocks, experiments, tables, or applied examples where relevant.\n"
        "## Exam Checklist\n"
        "Actionable checklist for preparation.\n"
        "## Quick Revision Cards\n"
        "A table of short Q/A flashcards.\n\n"
        f"Source:\n{source_text}"
    )
    return await openrouter.ask_openrouter(prompt, system=system_msg)


async def generate_chat_handout(session: dict, language: str = "en") -> str:
    if not openrouter.is_configured():
        raise HTTPException(status_code=400, detail="OpenRouter is not configured")

    messages = session.get("messages", [])
    transcript_lines = []
    for message in messages[-60:]:
        role = "Student" if message.get("role") == "user" else "Tutor"
        content = (message.get("text") or "").strip()
        if content:
            transcript_lines.append(f"{role}: {content[:3500]}")

    transcript = "\n\n".join(transcript_lines)[:MAX_HANDOUT_CONTEXT_CHARS]
    if not transcript.strip():
        raise HTTPException(status_code=400, detail="This chat has no content to convert yet")

    topic = session.get("topic") or "General"
    title = session.get("title") or "StudyBuddy Chat"
    system_msg = (
        "You are an expert teacher creating student handouts from tutoring conversations. "
        f"{language_instruction(language)} "
        "Turn the chat into clean, exam-ready notes. "
        "Preserve useful explanations, formulas, tables, code blocks, worked examples, and practical steps. "
        "Use Markdown, compact tables when useful, fenced code blocks for code, and LaTeX display math for calculations. "
        "Do not add unsupported facts; organize only what the chat actually covered."
    )
    prompt = (
        f"Chat title: {title}\n"
        f"Subject: {topic}\n\n"
        "Create a polished student handout/notes document from this chat.\n\n"
        "Required Markdown structure:\n"
        f"# {title} Notes\n"
        "## What We Studied\n"
        "## Key Concepts\n"
        "## Worked Examples and Practical Work\n"
        "## Important Tables, Formulas, or Code\n"
        "## Exam Preparation Checklist\n"
        "## Quick Revision Q/A\n\n"
        f"Chat transcript:\n{transcript}"
    )
    return await openrouter.ask_openrouter(prompt, system=system_msg)


@app.post("/auth/register")
async def register(payload: models.AuthRequest, response: Response):
    pool = require_pool()
    try:
        user = await crud.create_user(pool, payload.nickname, payload.password, payload.class_level)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    set_session_cookie(response, user["id"])
    return {"user": user}


@app.post("/auth/login")
async def login(payload: models.AuthRequest, response: Response):
    pool = require_pool()
    user = await crud.authenticate_user(pool, payload.nickname, payload.password)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid nickname or password")

    set_session_cookie(response, user["id"])
    return {"user": user}


@app.post("/auth/logout")
async def logout(response: Response):
    response.delete_cookie(security.SESSION_COOKIE)
    return {"ok": True}


@app.get("/auth/me")
async def me(user=Depends(require_user)):
    return {"user": user}


@app.patch("/me/profile")
async def update_my_profile(payload: models.UserProfileUpdate, user=Depends(require_user)):
    pool = require_pool()
    try:
        updated = await crud.update_user_class_level(pool, user["id"], payload.class_level)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"user": updated}


@app.get("/topics")
async def topics(user=Depends(require_user)):
    pool = require_pool()
    return {"topics": filter_topics_for_user(user, await crud.list_topics(pool))}


@app.get("/sessions")
async def sessions(user=Depends(require_user)):
    pool = require_pool()
    user_sessions = await crud.list_chat_sessions(pool, user["id"])
    return {"sessions": [session for session in user_sessions if topic_allowed_for_user(user, session["topic"])]}


@app.post("/sessions")
async def create_session(payload: models.SessionCreate, user=Depends(require_user)):
    pool = require_pool()
    topic_id = await require_existing_topic_id(pool, payload.topic or "General", user)
    provider = normalize_provider(payload.provider)
    session_id = await crud.create_chat_session(
        pool,
        user["id"],
        topic_id,
        provider,
        payload.title or "New Conversation",
    )
    return {"session_id": session_id}


@app.get("/sessions/{session_id}")
async def session_messages(session_id: int, user=Depends(require_user)):
    pool = require_pool()
    session = await crud.get_chat_messages(pool, user["id"], session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Chat session not found")
    if not topic_allowed_for_user(user, session["topic"]):
        raise HTTPException(status_code=404, detail="Chat session not found")
    return session


@app.delete("/sessions/{session_id}")
async def delete_session(session_id: int, user=Depends(require_user)):
    pool = require_pool()
    deleted = await crud.delete_chat_session(pool, user["id"], session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Chat session not found")
    return {"ok": True}


@app.get("/me/questions")
async def my_questions(user=Depends(require_user)):
    pool = require_pool()
    questions = await crud.list_user_questions(pool, user["id"])
    return {"questions": [question for question in questions if topic_allowed_for_user(user, question["topic"])]}


@app.get("/me/qa")
async def my_qa(user=Depends(require_user)):
    pool = require_pool()
    qa = await crud.list_user_qa_entries(pool, user["id"])
    return {"qa": [entry for entry in qa if topic_allowed_for_user(user, entry["topic"])]}


@app.post("/me/qa")
async def my_add_qa(payload: models.UserQAPairCreate, user=Depends(require_user)):
    pool = require_pool()
    try:
        await require_existing_topic(pool, payload.topic_id, user)
        qa_id = await crud.insert_user_qa_entry(
            pool,
            user["id"],
            payload.topic_id,
            payload.question,
            payload.answer,
        )
        await index_qa(pool, qa_id, payload.question)
        await cache_answer(payload.topic_id, payload.question, payload.answer)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"id": qa_id}


@app.patch("/me/qa/{qa_id}")
async def my_update_qa(qa_id: int, payload: models.QAPairUpdate, user=Depends(require_user)):
    pool = require_pool()
    try:
        await require_existing_topic(pool, payload.topic_id, user)
        qa = await crud.update_user_qa_entry(
            pool,
            user["id"],
            qa_id,
            payload.topic_id,
            payload.question,
            payload.answer,
        )
        await index_qa(pool, qa_id, payload.question)
        await cache_answer(payload.topic_id, payload.question, payload.answer)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"qa": qa}


@app.delete("/me/qa/{qa_id}")
async def my_delete_qa(qa_id: int, user=Depends(require_user)):
    pool = require_pool()
    try:
        existing = next(
            (
                entry
                for entry in await crud.list_user_qa_entries(pool, user["id"])
                if entry["id"] == qa_id and topic_allowed_for_user(user, entry["topic"])
            ),
            None,
        )
        if not existing:
            raise ValueError("Q/A entry not found")
        await crud.delete_user_qa_entry(pool, user["id"], qa_id)
        if existing:
            key = redis_cache.make_key("answer", existing["topic_id"], "en", crud.normalize_text(existing["question"]))
            await redis_cache.delete(redis_client(), key)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True}


@app.get("/me/documents")
async def my_documents(user=Depends(require_user)):
    pool = require_pool()
    documents = await crud.list_user_subject_documents(pool, user["id"])
    return {"documents": [document for document in documents if topic_allowed_for_user(user, document["topic"])]}


@app.post("/me/documents")
async def my_add_document(payload: models.UserDocumentCreate, user=Depends(require_user)):
    pool = require_pool()
    try:
        await require_existing_topic(pool, payload.topic_id, user)
        document_id = await crud.insert_subject_document(
            pool,
            payload.topic_id,
            payload.title,
            None,
            payload.content,
            user["id"],
        )
        await index_subject_document(pool, document_id, payload.topic_id, payload.content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"id": document_id}


@app.patch("/me/documents/{document_id}")
async def my_update_document(document_id: int, payload: models.DocumentUpdate, user=Depends(require_user)):
    pool = require_pool()
    try:
        await require_existing_topic(pool, payload.topic_id, user)
        document = await crud.update_user_subject_document(
            pool,
            user["id"],
            document_id,
            payload.topic_id,
            payload.title,
            payload.content,
        )
        await index_subject_document(pool, document_id, payload.topic_id, payload.content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"document": document}


@app.delete("/me/documents/{document_id}")
async def my_delete_document(document_id: int, user=Depends(require_user)):
    pool = require_pool()
    try:
        existing = next(
            (
                document
                for document in await crud.list_user_subject_documents(pool, user["id"])
                if document["id"] == document_id and topic_allowed_for_user(user, document["topic"])
            ),
            None,
        )
        if not existing:
            raise ValueError("Material not found")
        await crud.delete_user_subject_document(pool, user["id"], document_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True}


@app.post("/me/handout")
async def my_generate_handout(payload: models.HandoutRequest, user=Depends(require_user)):
    pool = require_pool()
    try:
        await require_existing_topic(pool, payload.topic_id, user)
        study_context = await crud.get_user_topic_study_context(pool, user["id"], payload.topic_id)
        language = normalize_language(payload.language)
        if language == "auto":
            context_text = json.dumps(study_context, ensure_ascii=False)[:6000]
            language = infer_language_from_text(context_text) or "en"
        language = script_output_language(language)
        handout = await generate_student_handout(study_context, language)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Handout generation failed: {exc}") from exc

    return {
        "topic": study_context["topic"],
        "summary": {
            "chat_sessions": len(study_context.get("sessions", [])),
            "saved_qa": len(study_context.get("qa", [])),
            "personal_materials": len(study_context.get("personal_documents", [])),
            "library_materials": len(study_context.get("library_documents", [])),
        },
        "handout": handout,
    }


@app.post("/me/chat_handout")
async def my_generate_chat_handout(payload: models.ChatHandoutRequest, user=Depends(require_user)):
    pool = require_pool()
    session = await crud.get_chat_messages(pool, user["id"], payload.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Chat session not found")
    if not topic_allowed_for_user(user, session["topic"]):
        raise HTTPException(status_code=404, detail="Chat session not found")
    try:
        language = normalize_language(payload.language)
        if language == "auto":
            context_text = "\n".join(message.get("text") or "" for message in session.get("messages", []))[:6000]
            language = infer_language_from_text(context_text) or "en"
        language = script_output_language(language)
        handout = await generate_chat_handout(session, language)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Chat handout generation failed: {exc}") from exc

    messages = session.get("messages", [])
    return {
        "topic": {"name": session.get("topic") or "General"},
        "session": {
            "id": session["id"],
            "title": session.get("title") or "StudyBuddy Chat",
            "topic": session.get("topic") or "General",
        },
        "summary": {
            "chat_messages": len(messages),
            "student_questions": sum(1 for message in messages if message.get("role") == "user"),
            "tutor_replies": sum(1 for message in messages if message.get("role") == "assistant"),
            "source": 1,
        },
        "handout": handout,
    }


async def stream_stored_answer(
    pool,
    user_id: int,
    topic_id: int,
    session_id: int,
    question: str,
    answer: str,
):
    for ch in answer:
        yield ch
        await asyncio.sleep(0.015)

    await crud.add_chat_message(pool, session_id, "assistant", answer, "saved")
    await crud.log_attempt(pool, user_id, topic_id, question, True)


async def stream_ai_answer(
    pool,
    user_id: int,
    topic_id: int,
    session_id: int,
    provider: str,
    prompt: str,
    log_question: str,
    system_msg: str,
    conversation_history: str = "",
    image_urls: Optional[List[str]] = None,
):
    effective_provider = provider

    if provider == "openrouter":
        stream = openrouter.stream_openrouter(
            prompt,
            history=conversation_history,
            system=system_msg,
            image_urls=image_urls,
        )
    else:
        stream = gemini.stream_gemini(prompt, history=conversation_history, image_urls=image_urls, system=system_msg)

    final_answer = ""
    async for chunk in stream:
        final_answer += chunk
        yield chunk

    await crud.add_chat_message(pool, session_id, "assistant", final_answer, effective_provider)
    await crud.log_attempt(pool, user_id, topic_id, log_question, False)
    qa_id = await crud.learn_answer(pool, topic_id, log_question, final_answer, user_id)
    await index_qa(pool, qa_id, log_question)


def normalize_provider(provider: Optional[str]) -> str:
    provider = crud.normalize_text(provider or "gemini").lower()
    if provider in {"ollama", "local"}:
        provider = "openrouter" if openrouter.is_configured() else "gemini"
    if provider == "openrouter" and not openrouter.is_configured():
        provider = "gemini"
    if provider not in {"gemini", "openrouter"}:
        raise HTTPException(status_code=400, detail="Provider must be 'gemini' or 'openrouter'")
    return provider


def normalize_language(language: Optional[str]) -> str:
    language = crud.normalize_text(language or "auto").lower()
    aliases = {
        "": "auto",
        "auto": "auto",
        "detect": "auto",
        "same": "auto",
        "english": "en",
        "en-us": "en",
        "en-gb": "en",
        "urdu": "ur",
        "roman urdu": "ur_roman",
        "roman-urdu": "ur_roman",
        "urdu roman": "ur_roman",
        "transliterated urdu": "ur_roman",
        "roman arabic": "ar_roman",
        "roman-arabic": "ar_roman",
        "arabic roman": "ar_roman",
        "arabizi": "ar_roman",
        "transliterated arabic": "ar_roman",
        "اردو": "ur",
        "arabic": "ar",
        "عربي": "ar",
        "العربية": "ar",
    }
    language = aliases.get(language, language)
    return language if language in {"auto", "en", "ur", "ur_roman", "ar", "ar_roman"} else "auto"


def infer_latin_transcript_language(words: List[str]) -> Optional[str]:
    if not words:
        return None

    text_line = f" {' '.join(words)} "
    roman_urdu_strong = {
        "kya", "kia", "kiya", "hota", "hoti", "hotay", "hote", "agr", "agar",
        "nahi", "nahin", "nai", "mein", "hai", "hain", "hy",
        "batao", "samjhao", "kaise", "kyun", "kon", "kahan",
        "mujhe", "mujhy", "tum", "aap", "ap", "mera", "meri",
        "apna", "bhi", "ye", "yeh", "woh", "kr", "kar", "karo",
        "kese", "kaise", "ho", "hal", "haal", "yaar", "tumhein", "tumhe", "kis",
        "ne", "banaya", "hey", "kon",
    }
    roman_urdu_weak = {"main", "ka", "ki", "ke", "ko", "se", "mai", "peshawar"}

    roman_arabic_strong = {
        "ana", "anta", "anti", "enti", "huwa", "hiya", "nahnu",
        "kayfa", "kaifa", "keef", "kef", "limadha", "limatha",
        "madha", "maadha", "ayna", "aina", "mata", "hal",
        "naam", "na3am", "shukran", "marhaba", "salam", "assalam",
        "alaykum", "alaikum", "haza", "hadha", "hadhihi", "mumkin",
        "afwan", "bikhair", "habibi", "allah", "inshallah",
        "mashaallah", "sabah", "masa", "talib", "taliba", "ustadh",
    }
    roman_arabic_weak = {"la", "ma", "min", "ila", "fi", "wa", "ya", "al"}

    urdu_score = sum(3 for word in words if word in roman_urdu_strong)
    urdu_score += sum(1 for word in words if word in roman_urdu_weak)
    arabic_score = sum(3 for word in words if word in roman_arabic_strong)
    arabic_score += sum(1 for word in words if word in roman_arabic_weak)

    if any(pattern in text_line for pattern in (
        " kya ", " kia ", " kiya ", " agr ", " agar ", " hota ", " hoti ",
        " nahi ", " nahin ", " mein ", " hai ", " hain ",
    )):
        urdu_score += 2
    if "me" in words and any(word in words for word in {"peshawar", "pakistan", "market", "price", "prices"}):
        if not any(word in words[:2] for word in {"tell", "show", "give", "explain"}):
            urdu_score += 3
    if any(pattern in text_line for pattern in (
        " ana ", " anta ", " anti ", " kayfa ", " kaifa ", " limadha ",
        " madha ", " shukran ", " salam ", " alaykum ",
    )):
        arabic_score += 2
    if any(char.isdigit() for char in text_line) and arabic_score:
        arabic_score += 2

    if urdu_score >= 4 and urdu_score > arabic_score:
        return "ur_roman"
    if arabic_score >= 4 and arabic_score > urdu_score:
        return "ar_roman"
    if urdu_score >= 5 and urdu_score == arabic_score:
        return "ur_roman"
    return None


def infer_language_from_text(text: str) -> Optional[str]:
    value = crud.normalize_text(text or "")
    if not value:
        return None

    arabic_script_chars = [char for char in value if "\u0600" <= char <= "\u06ff"]
    if arabic_script_chars:
        urdu_markers = set("ٹڈڑںےگچپژ")
        urdu_words = {"کیا", "ہوتا", "ہوتی", "میں", "نہیں", "ہے", "ہیں", "اور", "سے", "کو", "کی", "کے"}
        if any(char in urdu_markers for char in value) or any(word in value for word in urdu_words):
            return "ur"
        return "ar"

    words = phrase_words(value)
    if not words:
        return None

    transcript_language = infer_latin_transcript_language(words)
    if transcript_language:
        return transcript_language

    roman_urdu_terms = {
        "kya",
        "kia",
        "hota",
        "hoti",
        "hotay",
        "hote",
        "agr",
        "agar",
        "nahi",
        "nahin",
        "nai",
        "mein",
        "hai",
        "hain",
        "hy",
        "batao",
        "samjhao",
        "kaise",
        "kyun",
        "kon",
        "kahan",
    }
    roman_hits = sum(1 for word in words if word in roman_urdu_terms)
    has_urdu_pattern = any(
        phrase in f" {' '.join(words)} "
        for phrase in (" kya ", " kia ", " agr ", " agar ", " hota ", " nahi ", " nahin ", " mein ", " me ", " hai ")
    )
    if roman_hits >= 2 or (roman_hits >= 1 and has_urdu_pattern and len(words) <= 14):
        return "ur_roman"
    return "en"


def script_output_language(language: str) -> str:
    if language == "ur_roman":
        return "ur"
    if language == "ar_roman":
        return "ar"
    return language


def output_script_directive(language: str) -> str:
    if language == "ur":
        return (
            "MANDATORY OUTPUT SCRIPT: Urdu script only for all normal explanation text. "
            "Do not write Roman Urdu. Do not translate the student's Roman Urdu phrase; just answer naturally in Urdu."
        )
    if language == "ar":
        return (
            "MANDATORY OUTPUT SCRIPT: Arabic script only for all normal explanation text. "
            "Do not write Roman Arabic/Arabizi. Do not translate the student's Roman Arabic phrase; just answer naturally in Arabic."
        )
    return ""


def resolve_response_language(
    requested_language: Optional[str],
    question: str,
    file_context: str = "",
    chat_history: Optional[List[dict]] = None,
) -> str:
    language = normalize_language(requested_language)
    if language != "auto":
        return script_output_language(language)

    detected = infer_language_from_text(question)
    default_file_prompt = question.lower().startswith("please read the attached file")
    if detected and not (
        detected == "en" and (looks_like_followup_fragment(question) or (file_context and default_file_prompt))
    ):
        return script_output_language(detected)

    if file_context:
        detected = infer_language_from_text(file_context[:3000])
        if detected:
            return script_output_language(detected)

    for message in reversed((chat_history or [])[:-1]):
        if message.get("role") != "user":
            continue
        detected = infer_language_from_text(message.get("text") or "")
        if detected and detected != "en":
            return script_output_language(detected)
    if infer_language_from_text(question) == "en":
        return "en"
    return "en"


def language_instruction(language: str) -> str:
    if language == "ur":
        return (
            "Reply in Urdu using clear, student-friendly Urdu. "
            "Use Urdu script for the full natural-language answer. Do not use Roman Urdu or English sentences. "
            "Keep technical keywords, code, formulas, units, and file names unchanged when needed. "
            "Use right-to-left friendly Markdown."
        )
    if language == "ur_roman":
        return (
            "The student is using Roman Urdu / Urdu transliteration. "
            "Reply in proper Urdu script, not Roman Urdu, using clear student-friendly wording. "
            "Keep technical keywords, code, formulas, units, and file names unchanged when needed."
        )
    if language == "ar":
        return (
            "Reply in Arabic using clear, student-friendly Modern Standard Arabic. "
            "Use Arabic script for the full natural-language answer. Do not use Roman Arabic/Arabizi or English sentences. "
            "Keep technical keywords, code, formulas, units, and file names unchanged when needed. "
            "Use right-to-left friendly Markdown."
        )
    if language == "ar_roman":
        return (
            "The student is using Roman Arabic / Arabizi transliteration. "
            "Reply in proper Arabic script, not Roman Arabic, using clear student-friendly wording. "
            "Keep technical keywords, code, formulas, units, and file names unchanged when needed."
        )
    return "Reply in English unless the student explicitly asks for another language."


def build_conversation_context(chat_history: List[dict], output_language: str = "en") -> str:
    previous_messages = chat_history[:-1]
    if not previous_messages:
        return ""

    force_script_language = output_language in {"ur", "ar"}

    latest_user_index = None
    for index in range(len(previous_messages) - 1, -1, -1):
        if previous_messages[index].get("role") == "user":
            latest_user_index = index
            break

    latest_exchange = []
    if latest_user_index is not None:
        for message in previous_messages[latest_user_index:]:
            if message.get("role") == "user":
                role = "Student"
            elif force_script_language:
                role = "Prior tutor reply (meaning only; ignore its language/script)"
            else:
                role = "Tutor"
            content = crud.normalize_text(message.get("text") or "")
            if content:
                latest_exchange.append(f"{role}: {content[:1800]}")

    student_trail_lines = []
    for message in previous_messages:
        if message.get("role") != "user":
            continue
        content = crud.normalize_text(message.get("text") or "")
        if content:
            student_trail_lines.append(f"- {content[:650]}")

    recent_lines = []
    for message in previous_messages[-MAX_HISTORY_MESSAGES:]:
        if message.get("role") == "user":
            role = "Student"
        elif force_script_language:
            role = "Prior tutor reply (meaning only; ignore its language/script)"
        else:
            role = "Tutor"
        content = crud.normalize_text(message.get("text") or "")
        if content:
            recent_lines.append(f"{role}: {content[:1200]}")

    user_questions = [
        crud.normalize_text(message.get("text") or "")
        for message in previous_messages
        if message.get("role") == "user" and crud.normalize_text(message.get("text") or "")
    ]
    tutor_replies = [
        crud.normalize_text(message.get("text") or "")
        for message in previous_messages
        if message.get("role") == "assistant" and crud.normalize_text(message.get("text") or "")
    ]

    aggregate_parts = []
    if user_questions:
        aggregate_parts.append(
            "Student question trail:\n"
            + "\n".join(f"- {question[:500]}" for question in user_questions[-10:])
        )
    if tutor_replies and not force_script_language:
        aggregate_parts.append(
            "Tutor answer trail:\n"
            + "\n".join(f"- {reply[:650]}" for reply in tutor_replies[-8:])
        )

    context_blocks = []
    if latest_exchange:
        context_blocks.append(
            "MOST RECENT EXCHANGE - use this first for pronouns, follow-ups, corrections, and continuation:\n"
            + "\n".join(latest_exchange)[-MAX_RECENT_EXCHANGE_CHARS:]
        )
    if student_trail_lines:
        context_blocks.append(
            "RECENT STUDENT INTENT TRAIL - use this to resolve short fragments and reconnect interrupted topics:\n"
            + "\n".join(student_trail_lines[-10:])[-MAX_STUDENT_TRAIL_CHARS:]
        )
    if recent_lines:
        context_blocks.append(
            "RECENT CHAT WINDOW - use for local continuity:\n"
            + "\n".join(recent_lines)[-MAX_HISTORY_CHARS:]
        )
    if aggregate_parts:
        context_blocks.append(
            "AGGREGATE CHAT CONTEXT - use only if it is relevant to the new question:\n"
            + "\n\n".join(aggregate_parts)[-MAX_AGGREGATE_CHAT_CHARS:]
        )

    return "\n\n---\n\n".join(context_blocks)


def looks_like_followup_fragment(question: str) -> bool:
    text = crud.normalize_text(question).strip()
    if not text:
        return False

    lowered = text.lower()
    words = lowered.replace("/", " ").replace("-", " ").split()
    followup_terms = {
        "it",
        "this",
        "that",
        "these",
        "those",
        "same",
        "again",
        "continue",
        "more",
        "explain",
        "why",
        "how",
        "low",
        "prices",
        "price",
    }
    if any(term in words for term in followup_terms) and len(words) <= 8:
        return True
    if len(words) <= 4 and not text.endswith("?"):
        return True
    if len(words) <= 7 and "/" in text:
        return True
    return False


def phrase_words(text: str) -> List[str]:
    cleaned = crud.normalize_text(text).lower()
    for char in "/,-;:()[]{}":
        cleaned = cleaned.replace(char, " ")
    return [word.strip("?.!") for word in cleaned.split() if word.strip("?.!")]


def is_modifier_phrase(text: str) -> bool:
    words = phrase_words(text)
    if not words:
        return False

    modifier_words = {
        "low",
        "lowest",
        "cheap",
        "cheapest",
        "affordable",
        "budget",
        "price",
        "prices",
        "rate",
        "rates",
        "cost",
        "in",
        "near",
        "around",
        "me",
        "peshawar",
        "market",
        "markets",
        "shop",
        "shops",
        "where",
        "buy",
        "purchase",
    }
    modifier_hits = sum(1 for word in words if word in modifier_words)
    return modifier_hits >= max(1, len(words) - 1)


def is_item_phrase(text: str) -> bool:
    words = phrase_words(text)
    if not words or is_modifier_phrase(text):
        return False
    return len(words) <= 8


def resolve_followup_question(question: str, chat_history: List[dict]) -> str:
    previous_messages = chat_history[:-1]
    if not previous_messages or not looks_like_followup_fragment(question):
        return ""

    previous_student_messages = [
        crud.normalize_text(message.get("text") or "")
        for message in previous_messages
        if message.get("role") == "user" and crud.normalize_text(message.get("text") or "")
    ]
    if not previous_student_messages:
        return ""

    current_is_modifier = is_modifier_phrase(question)
    current_is_item = is_item_phrase(question)

    recent_candidates = previous_student_messages[-8:]
    last_item = next((item for item in reversed(recent_candidates) if is_item_phrase(item)), "")
    last_modifier = next((item for item in reversed(recent_candidates) if is_modifier_phrase(item)), "")

    if current_is_modifier and last_item:
        return f"{question} for {last_item}"
    if current_is_item and last_modifier:
        return f"{last_modifier} for {question}"

    last_question = previous_student_messages[-1]
    if last_question and last_question.lower() != question.lower():
        return f"{question} in relation to: {last_question}"
    return ""


def build_context_resolution_prompt(question: str, chat_history: List[dict]) -> str:
    previous_messages = chat_history[:-1]
    if not previous_messages:
        return ""

    recent_student_messages = []
    for message in previous_messages:
        if message.get("role") != "user":
            continue
        content = crud.normalize_text(message.get("text") or "")
        if content:
            recent_student_messages.append(content[:700])

    if not recent_student_messages:
        return ""

    fragment_hint = ""
    if looks_like_followup_fragment(question):
        fragment_hint = (
            "\nThe new message is short or fragment-like, so actively merge it with the nearest relevant "
            "recent student message(s) before answering."
        )

    resolved_question = resolve_followup_question(question, chat_history)
    resolved_block = ""
    if resolved_question:
        resolved_block = (
            f"\nResolved combined question you must answer if it fits the trail: {resolved_question}\n"
            "If this resolved question is sensible, answer it directly and do not give a generic standalone answer."
        )

    return (
        "Context resolution task:\n"
        f"New student message: {question}\n"
        "Recent student messages, oldest to newest:\n"
        + "\n".join(f"- {message}" for message in recent_student_messages[-10:])
        + "\n\nDecide whether the new message is standalone or a follow-up. "
        "If it is related to the recent trail, answer the combined intent directly. "
        "If it is unrelated, answer only the new message. "
        "Do not answer a vague marketplace/location phrase as generic shopping advice when the recent trail names the item or subject."
        f"{resolved_block}"
        f"{fragment_hint}"
    )


async def handle_question(
    user,
    topic: str,
    question: str,
    provider: Optional[str] = "gemini",
    session_id: Optional[int] = None,
    uploaded_file: Optional[UploadFile] = None,
    language: Optional[str] = "auto",
):
    topic = crud.normalize_text(topic or "General")
    question = crud.normalize_text(question or "")
    provider = normalize_provider(provider)
    requested_language = normalize_language(language)

    if not question:
        raise HTTPException(status_code=400, detail="Question is required")

    pool = require_pool()
    topic_id = await require_existing_topic_id(pool, topic, user)
    if session_id:
        existing_session = await crud.get_chat_messages(pool, user["id"], session_id)
        if not existing_session or not topic_allowed_for_user(user, existing_session["topic"]):
            raise HTTPException(status_code=404, detail="Chat session not found")
        if existing_session.get("topic_id") != topic_id:
            session_id = None
    session_id = await crud.ensure_chat_session(
        pool,
        user["id"],
        session_id,
        topic_id,
        provider,
        question,
    )
    await crud.add_chat_message(pool, session_id, "user", question, provider)

    # Fetch chat history for context
    session_data = await crud.get_chat_messages(pool, user["id"], session_id)
    chat_history = session_data.get("messages", []) if session_data else []
    context_resolution_prompt = build_context_resolution_prompt(question, chat_history)
    resolved_followup_question = resolve_followup_question(question, chat_history)
    has_prior_chat = bool(chat_history[:-1])

    uploaded_context = await file_reader.extract_upload_context(uploaded_file)
    file_context = uploaded_context["text"]
    uploaded_images = uploaded_context["images"]
    uploaded_ocr_images = uploaded_context.get("ocr_images") or uploaded_images
    ocr_context = await extract_vision_ocr_context(provider, uploaded_ocr_images)
    if ocr_context:
        file_context = "\n\n".join(part for part in [file_context, ocr_context] if part)
    document_context = await crud.get_topic_documents_context(pool, topic_id)
    if file_context:
        file_context = file_context[:MAX_FILE_CONTEXT_CHARS]
    if document_context:
        document_context = document_context[:MAX_DOCUMENT_CONTEXT_CHARS]
    language = resolve_response_language(requested_language, question, file_context, chat_history)
    conversation_history = build_conversation_context(chat_history, language)

    use_saved_answer = language == "en" and not file_context and not has_prior_chat
    answer_cache_key = redis_cache.make_key("answer", topic_id, language, question)
    if use_saved_answer:
        cached_answer = await redis_cache.get_json(redis_client(), answer_cache_key)
        if cached_answer:
            return StreamingResponse(
                stream_stored_answer(pool, user["id"], topic_id, session_id, question, cached_answer),
                media_type="text/plain",
                headers=stream_headers(session_id),
            )

    if use_saved_answer:
        stored_answer, exact = await asyncio.wait_for(
            crud.get_answer(pool, topic_id, question),
            timeout=DB_TIMEOUT_SECONDS,
        )

        if exact:
            await redis_cache.set_json(redis_client(), answer_cache_key, stored_answer, redis_cache.ANSWER_CACHE_TTL_SECONDS)
            return StreamingResponse(
                stream_stored_answer(pool, user["id"], topic_id, session_id, question, stored_answer),
                media_type="text/plain",
                headers=stream_headers(session_id),
            )

    question_embedding = await safe_embed(question)
    if question_embedding and use_saved_answer:
        stored_answer, similar = await crud.get_similar_answer(pool, topic_id, question_embedding)
        if similar:
            await redis_cache.set_json(redis_client(), answer_cache_key, stored_answer, redis_cache.ANSWER_CACHE_TTL_SECONDS)
            return StreamingResponse(
                stream_stored_answer(pool, user["id"], topic_id, session_id, question, stored_answer),
                media_type="text/plain",
                headers=stream_headers(session_id),
            )

    if question_embedding:
        vector_context = await crud.get_topic_vector_context(pool, topic_id, question_embedding)
        if vector_context:
            document_context = vector_context[:MAX_DOCUMENT_CONTEXT_CHARS]

    ai_question = question
    script_directive = output_script_directive(language)
    if context_resolution_prompt:
        answer_target = resolved_followup_question or question
        ai_question = (
            f"{context_resolution_prompt}\n\n"
            f"Answer this student intent now:\n{answer_target}\n\n"
            f"Original new message: {question}"
        )
    if script_directive:
        ai_question = f"{script_directive}\n\n{ai_question}\n\n{script_directive}"

    context_blocks = []
    if document_context:
        context_blocks.append(f"Subject study material from the database:\n{document_context}")
    if file_context:
        context_blocks.append(
            "Student uploaded file context:\n"
            "Important: read the entire uploaded context, including sections after any table. "
            "If a detected PDF section outline is present, use it to avoid stopping early.\n\n"
            f"{file_context}"
        )

    if context_blocks:
        ai_question = (
            f"{ai_question}\n\nUse this subject or uploaded-file context when it is relevant:\n\n"
            + "\n\n".join(context_blocks)
        )

    system_msg = (
        "You are a helpful middle-school tutor. "
        f"{language_instruction(language)} "
        "Before answering, compare the new question with the most recent student question and tutor answer in the chat context. "
        "If the new question is a follow-up, uses pronouns like this/it/that, asks to continue, asks for correction, or is otherwise highly related, answer according to the most recent exchange. "
        "Also check the recent student intent trail; if the latest tutor answer was generic or asked for clarification, rely on the student's message trail instead of treating the new message as standalone. "
        "Also consider the aggregate chat context when it is clearly relevant. "
        "If the aggregate chat context appears mostly unrelated to the new question, do not drag it in; answer the new question directly, while still honoring the most recent relevant exchange. "
        "Answer clearly in simple student-friendly language. "
        "Answer naturally; do not translate or explain the student's wording unless the student asks for translation. "
        "The required output language/script in this system message overrides the language/script used in previous tutor replies. "
        "Use Markdown deliberately so practical work stands apart from explanation text. "
        "For programming, commands, pseudo-code, algorithms, or technical examples, use fenced code blocks with the language name, such as ```python. "
        "For calculations, formulas, equations, physics/chemistry/math working, or accounting-style steps, use LaTeX display math with $$...$$ and show step-by-step working on separate lines. "
        "When the question involves rows, columns, comparisons, schedules, grades, or datasets, "
        "use compact Markdown tables where they make the answer easier to read. "
        "For worked examples, experiments, practical notes, or important warnings, use short Markdown blockquotes. "
        "When an uploaded PDF is provided, inspect the whole extracted context and do not stop at the first table; "
        "continue through later sections shown in the detected outline. "
        "When an OCR transcript is provided for Urdu/Arabic/image text, trust that transcript first, preserve its script, "
        "and use the attached image only to verify doubtful words. "
        "Keep the first answer concise, and expand only when the student asks."
    )

    return StreamingResponse(
        stream_ai_answer(
            pool,
            user["id"],
            topic_id,
            session_id,
            provider,
            ai_question,
            question,
            system_msg,
            conversation_history,
            uploaded_images,
        ),
        media_type="text/plain",
        headers=stream_headers(session_id),
    )

# -------------------------------------------------
# STREAM ASK ENDPOINT
# -------------------------------------------------
@app.post("/ask")
async def ask_question(payload: models.QuestionRequest, user=Depends(require_user)):
    return await handle_question(
        user,
        payload.topic,
        payload.question,
        payload.provider,
        payload.session_id,
        language=payload.language,
    )


@app.post("/ask_with_file")
async def ask_question_with_file(
    nickname: str = Form("student"),
    topic: str = Form("General"),
    question: str = Form(...),
    provider: str = Form("gemini"),
    session_id: Optional[int] = Form(None),
    language: str = Form("auto"),
    uploaded_file: Optional[UploadFile] = File(None),
    user=Depends(require_user),
):
    return await handle_question(user, topic, question, provider, session_id, uploaded_file, language)

# -------------------------------------------------
# ADD Q/A ADMIN
# -------------------------------------------------
@app.post("/add_qa")
async def add_qa(
    pair: models.NewQAPair,
    x_admin_key: Optional[str] = Header(None),
    user=Depends(require_admin),
):
    if ADMIN_API_KEY and x_admin_key and x_admin_key != ADMIN_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid admin key")

    pool = require_pool()

    if not pair.question.strip() or not pair.answer.strip():
        raise HTTPException(status_code=400, detail="Question and answer are required")

    topic_id = await crud.get_topic_id(pool, pair.topic, user["id"])
    qa_id = await crud.insert_qa(pool, topic_id, pair.question, pair.answer, created_by=user["id"])
    await index_qa(pool, qa_id, pair.question)
    await cache_answer(topic_id, pair.question, pair.answer)

    return {"msg": "Q&A pair saved successfully"}


@app.post("/admin/topics")
async def admin_add_topic(topic: models.Topic, user=Depends(require_admin)):
    pool = require_pool()
    topic_id = await crud.get_topic_id(pool, topic.name, user["id"])
    return {"id": topic_id, "name": crud.normalize_text(topic.name)}


@app.get("/admin/stats")
async def admin_stats(user=Depends(require_admin)):
    pool = require_pool()
    return await crud.get_admin_stats(pool)


@app.get("/admin/users")
async def admin_users(user=Depends(require_admin)):
    pool = require_pool()
    return {"users": await crud.list_admin_users(pool)}


@app.patch("/admin/users/{user_id}")
async def admin_update_user(user_id: int, payload: models.AdminUserUpdate, user=Depends(require_admin)):
    pool = require_pool()
    try:
        updated = None
        if payload.role is not None:
            updated = await crud.update_user_role(pool, user_id, payload.role)
        if payload.suspended is not None:
            if user_id == user["id"] and payload.suspended:
                raise ValueError("You cannot suspend your own account")
            updated = await crud.set_user_suspended(pool, user_id, payload.suspended)
        if updated is None:
            raise ValueError("No user changes were provided")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"user": updated}


@app.patch("/admin/users/{user_id}/password")
async def admin_update_user_password(
    user_id: int,
    payload: models.AdminPasswordUpdate,
    user=Depends(require_admin),
):
    pool = require_pool()
    try:
        updated = await crud.update_user_password(pool, user_id, payload.password)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"user": updated}


@app.delete("/admin/users/{user_id}")
async def admin_delete_user(user_id: int, user=Depends(require_admin)):
    if user_id == user["id"]:
        raise HTTPException(status_code=400, detail="You cannot delete your own account")

    pool = require_pool()
    try:
        await crud.delete_user(pool, user_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True}


@app.get("/admin/topics")
async def admin_topics(user=Depends(require_admin)):
    pool = require_pool()
    return {"topics": await crud.list_admin_topics(pool)}


@app.post("/admin/curriculum/crawl")
async def admin_crawl_curriculum(payload: models.CurriculumCrawlRequest, user=Depends(require_admin)):
    pool = require_pool()
    source_url = payload.source_url or curriculum_crawler.DEFAULT_BISEP_CURRICULUM_URL
    min_class = max(6, min(12, int(payload.min_class)))
    max_class = max(min_class, min(12, int(payload.max_class)))
    max_documents = max(1, min(int(payload.max_documents), 40))

    try:
        links = await curriculum_crawler.discover_curriculum_links(source_url, min_class, max_class)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Could not read official curriculum page: {exc}") from exc

    links = links[:max_documents]
    if payload.dry_run:
        return {
            "source_url": source_url,
            "dry_run": True,
            "discovered": [
                {
                    "subject": link.subject,
                    "url": link.url,
                    "grades": link.grades,
                    "grade_label": link.grade_label,
                }
                for link in links
            ],
            "saved": [],
        }

    saved = []
    errors = []
    pdf_cache = {}
    for link in links:
        try:
            extracted_text = pdf_cache.get(link.url)
            if extracted_text is None:
                extracted_text = await curriculum_crawler.fetch_pdf_text(link.url)
                pdf_cache[link.url] = extracted_text

            for grade in link.grades:
                topic_name = f"Class {grade} {link.subject}"
                topic_id = await crud.get_topic_id(pool, topic_name, user["id"])
                title = f"Official BISEP Curriculum: Class {grade} {link.subject}"
                content = curriculum_crawler.curriculum_content(
                    link.subject,
                    link.url,
                    grade,
                    link.grade_label,
                    extracted_text,
                )
                document_id = await crud.upsert_curriculum_document(
                    pool,
                    topic_id,
                    title,
                    content,
                    link.url,
                    grade,
                    link.subject,
                    user["id"],
                )
                await index_subject_document(pool, document_id, topic_id, content)
                saved.append(
                    {
                        "topic": topic_name,
                        "topic_id": topic_id,
                        "document_id": document_id,
                        "subject": link.subject,
                        "class": grade,
                        "source_url": link.url,
                    }
                )
        except Exception as exc:
            errors.append({"subject": link.subject, "url": link.url, "error": str(exc)})

    return {
        "source_url": source_url,
        "dry_run": False,
        "discovered_count": len(links),
        "saved_count": len(saved),
        "saved": saved,
        "errors": errors,
    }


@app.patch("/admin/topics/{topic_id}")
async def admin_update_topic(topic_id: int, payload: models.TopicUpdate, user=Depends(require_admin)):
    pool = require_pool()
    try:
        topic = await crud.update_topic(pool, topic_id, payload.name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"topic": topic}


@app.delete("/admin/topics/{topic_id}")
async def admin_delete_topic(topic_id: int, user=Depends(require_admin)):
    pool = require_pool()
    try:
        await crud.delete_topic(pool, topic_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True}


@app.get("/admin/qa")
async def admin_qa(topic_id: Optional[int] = None, user=Depends(require_admin)):
    pool = require_pool()
    return {"qa": await crud.list_qa_entries(pool, topic_id)}


@app.patch("/admin/qa/{qa_id}")
async def admin_update_qa(qa_id: int, payload: models.QAPairUpdate, user=Depends(require_admin)):
    pool = require_pool()
    try:
        qa = await crud.update_qa_entry(
            pool,
            qa_id,
            payload.topic_id,
            payload.question,
            payload.answer,
            payload.source or "admin",
            bool(payload.learned),
        )
        await index_qa(pool, qa_id, payload.question)
        await cache_answer(payload.topic_id, payload.question, payload.answer)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"qa": qa}


@app.delete("/admin/qa/{qa_id}")
async def admin_delete_qa(qa_id: int, user=Depends(require_admin)):
    pool = require_pool()
    try:
        existing_entries = await crud.list_qa_entries(pool)
        existing = next((entry for entry in existing_entries if entry["id"] == qa_id), None)
        await crud.delete_qa_entry(pool, qa_id)
        if existing:
            key = redis_cache.make_key("answer", existing["topic_id"], "en", crud.normalize_text(existing["question"]))
            await redis_cache.delete(redis_client(), key)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True}


@app.get("/admin/documents")
async def admin_documents(user=Depends(require_admin)):
    pool = require_pool()
    return {"documents": await crud.list_subject_documents(pool)}


@app.post("/admin/ai/generate_qa")
async def admin_ai_generate_qa(
    topic: str = Form("General"),
    title: str = Form("Study material"),
    content: str = Form(""),
    count: int = Form(5),
    uploaded_file: Optional[UploadFile] = File(None),
    user=Depends(require_admin),
):
    uploaded_context = await file_reader.extract_upload_context(uploaded_file)
    final_content = "\n\n".join(
        part for part in [crud.normalize_text(title), content.strip(), uploaded_context["text"].strip()] if part
    )
    if not final_content and not uploaded_context["images"]:
        raise HTTPException(status_code=400, detail="Add material content or upload a file first")

    admin_ocr_images = uploaded_context.get("ocr_images") or uploaded_context["images"]
    try:
        drafts = await generate_admin_qa_drafts(
            crud.normalize_text(topic or "General"),
            crud.normalize_text(title or "Study material"),
            final_content,
            admin_ocr_images,
            count,
        )
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"OpenRouter generation failed: {exc}") from exc

    return {"qa": drafts}


@app.post("/admin/documents")
async def admin_add_document(
    topic: str = Form(...),
    title: str = Form(...),
    content: str = Form(""),
    uploaded_file: Optional[UploadFile] = File(None),
    user=Depends(require_admin),
):
    pool = require_pool()
    topic_id = await crud.get_topic_id(pool, topic, user["id"])

    uploaded_context = await file_reader.extract_upload_context(uploaded_file)
    uploaded_text = uploaded_context["text"]
    uploaded_ocr = await extract_vision_ocr_context("openrouter", uploaded_context.get("ocr_images") or [])
    if uploaded_ocr:
        uploaded_text = "\n\n".join(part for part in [uploaded_text, uploaded_ocr] if part)
    final_content = "\n\n".join(part for part in [content.strip(), uploaded_text.strip()] if part)

    try:
        document_id = await crud.insert_subject_document(
            pool,
            topic_id,
            title,
            uploaded_file.filename if uploaded_file else None,
            final_content,
            user["id"],
        )
        await index_subject_document(pool, document_id, topic_id, final_content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {"msg": "Study material saved"}


@app.patch("/admin/documents/{document_id}")
async def admin_update_document(document_id: int, payload: models.DocumentUpdate, user=Depends(require_admin)):
    pool = require_pool()
    try:
        document = await crud.update_subject_document(
            pool,
            document_id,
            payload.topic_id,
            payload.title,
            payload.content,
        )
        await index_subject_document(pool, document_id, payload.topic_id, payload.content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"document": document}


@app.delete("/admin/documents/{document_id}")
async def admin_delete_document(document_id: int, user=Depends(require_admin)):
    pool = require_pool()
    try:
        await crud.delete_subject_document(pool, document_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True}
