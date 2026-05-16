import asyncpg
from typing import Any, Dict, List, Optional, Tuple

from . import security


def normalize_text(value: str) -> str:
    return " ".join((value or "").strip().split())


def iso(value):
    return value.isoformat() if value else None


def vector_literal(embedding: List[float]) -> str:
    return "[" + ",".join(f"{float(value):.8f}" for value in embedding) + "]"


def chunk_text(content: str, max_chars: int = 1200, overlap: int = 120) -> List[str]:
    content = (content or "").strip()
    if not content:
        return []

    paragraphs = [part.strip() for part in content.splitlines() if part.strip()]
    chunks: List[str] = []
    current = ""
    for paragraph in paragraphs:
        if len(current) + len(paragraph) + 2 <= max_chars:
            current = f"{current}\n\n{paragraph}".strip()
            continue
        if current:
            chunks.append(current)
        current = paragraph
        while len(current) > max_chars:
            chunks.append(current[:max_chars])
            current = current[max_chars - overlap :]
    if current:
        chunks.append(current)

    return chunks[:24]


def public_user(row: asyncpg.Record) -> Dict[str, Any]:
    suspended_at = row["suspended_at"] if "suspended_at" in row else None
    class_level = row["class_level"] if "class_level" in row else None
    return {
        "id": row["id"],
        "nickname": row["nickname"],
        "role": row["role"],
        "is_admin": row["role"] == "admin",
        "class_level": class_level,
        "suspended": bool(suspended_at),
        "suspended_at": iso(suspended_at),
    }


# ---------------- AUTH / USERS ----------------
async def count_users(pool: asyncpg.Pool) -> int:
    async with pool.acquire() as conn:
        return await conn.fetchval("SELECT COUNT(*) FROM users WHERE password_hash IS NOT NULL")


def normalize_class_level(class_level: Optional[int]) -> Optional[int]:
    if class_level is None:
        return None
    try:
        class_level = int(class_level)
    except (TypeError, ValueError) as exc:
        raise ValueError("Class must be from 6 to 12") from exc
    if class_level < 6 or class_level > 12:
        raise ValueError("Class must be from 6 to 12")
    return class_level


async def create_user(pool: asyncpg.Pool, nickname: str, password: str, class_level: Optional[int] = None) -> Dict[str, Any]:
    nickname = normalize_text(nickname)
    if len(nickname) < 2:
        raise ValueError("Nickname must be at least 2 characters")
    if len(password) < 6:
        raise ValueError("Password must be at least 6 characters")
    class_level = normalize_class_level(class_level)

    role = "admin" if await count_users(pool) == 0 else "student"
    if role == "student" and class_level is None:
        raise ValueError("Class is required for student accounts")
    password_hash = security.hash_password(password)

    async with pool.acquire() as conn:
        try:
            row = await conn.fetchrow(
                """
                INSERT INTO users (nickname, password_hash, role, class_level)
                VALUES ($1, $2, $3, $4)
                RETURNING id, nickname, role, class_level, suspended_at
                """,
                nickname,
                password_hash,
                role,
                class_level,
            )
        except asyncpg.UniqueViolationError as exc:
            existing = await conn.fetchrow(
                "SELECT id, nickname, password_hash, role, class_level FROM users WHERE nickname=$1",
                nickname,
            )
            if not existing or existing["password_hash"]:
                raise ValueError("That nickname is already taken") from exc

            row = await conn.fetchrow(
                """
                UPDATE users
                SET password_hash=$2, role=$3, class_level=$4
                WHERE id=$1
                RETURNING id, nickname, role, class_level, suspended_at
                """,
                existing["id"],
                password_hash,
                role,
                class_level,
            )

    return public_user(row)


async def authenticate_user(pool: asyncpg.Pool, nickname: str, password: str) -> Optional[Dict[str, Any]]:
    nickname = normalize_text(nickname)
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT id, nickname, password_hash, role, class_level, suspended_at FROM users WHERE nickname=$1",
            nickname,
        )

        if not row or row["suspended_at"] or not security.verify_password(password, row["password_hash"]):
            return None

        await conn.execute("UPDATE users SET last_login_at=now() WHERE id=$1", row["id"])
        return public_user(row)


async def get_user_by_id(pool: asyncpg.Pool, user_id: int) -> Optional[Dict[str, Any]]:
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT id, nickname, role, class_level, suspended_at FROM users WHERE id=$1",
            user_id,
        )

    return public_user(row) if row else None


async def update_user_class_level(pool: asyncpg.Pool, user_id: int, class_level: int) -> Dict[str, Any]:
    class_level = normalize_class_level(class_level)
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            UPDATE users
            SET class_level=$2
            WHERE id=$1
            RETURNING id, nickname, role, class_level, suspended_at
            """,
            user_id,
            class_level,
        )
    if not row:
        raise ValueError("User not found")
    return public_user(row)


async def list_admin_users(pool: asyncpg.Pool) -> List[Dict[str, Any]]:
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT u.id, u.nickname, u.role, u.class_level, u.created_at, u.last_login_at, u.suspended_at,
                   COUNT(DISTINCT s.id) AS sessions,
                   COUNT(DISTINCT qh.id) AS attempts,
                   COUNT(DISTINCT cm.id) AS messages
            FROM users u
            LEFT JOIN chat_sessions s ON s.user_id=u.id
            LEFT JOIN quiz_history qh ON qh.user_id=u.id
            LEFT JOIN chat_messages cm ON cm.session_id=s.id
            GROUP BY u.id
            ORDER BY u.created_at DESC
            """
        )

    return [
        {
            "id": row["id"],
            "nickname": row["nickname"],
            "role": row["role"],
            "is_admin": row["role"] == "admin",
            "class_level": row["class_level"],
            "suspended": bool(row["suspended_at"]),
            "suspended_at": iso(row["suspended_at"]),
            "sessions": row["sessions"],
            "attempts": row["attempts"],
            "messages": row["messages"],
            "created_at": iso(row["created_at"]),
            "last_login_at": iso(row["last_login_at"]),
        }
        for row in rows
    ]


async def update_user_role(pool: asyncpg.Pool, user_id: int, role: str) -> Dict[str, Any]:
    role = normalize_text(role).lower()
    if role not in {"student", "admin"}:
        raise ValueError("Role must be student or admin")

    async with pool.acquire() as conn:
        current = await conn.fetchrow("SELECT role, class_level, suspended_at FROM users WHERE id=$1", user_id)
        if not current:
            raise ValueError("User not found")
        if role == "student" and current["class_level"] is None:
            raise ValueError("Set a class before making this user a student")
        if role != "admin":
            admin_count = await conn.fetchval("SELECT COUNT(*) FROM users WHERE role='admin' AND suspended_at IS NULL")
            current_role = current["role"]
            if current_role == "admin" and admin_count <= 1:
                raise ValueError("At least one active admin account is required")

        row = await conn.fetchrow(
            """
            UPDATE users
            SET role=$2
            WHERE id=$1
            RETURNING id, nickname, role, class_level, suspended_at
            """,
            user_id,
            role,
        )

    if not row:
        raise ValueError("User not found")

    return public_user(row)


async def update_user_password(pool: asyncpg.Pool, user_id: int, password: str) -> Dict[str, Any]:
    if len(password or "") < 6:
        raise ValueError("Password must be at least 6 characters")

    password_hash = security.hash_password(password)
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            UPDATE users
            SET password_hash=$2
            WHERE id=$1
            RETURNING id, nickname, role, class_level, suspended_at
            """,
            user_id,
            password_hash,
        )

    if not row:
        raise ValueError("User not found")
    return public_user(row)


async def set_user_suspended(pool: asyncpg.Pool, user_id: int, suspended: bool) -> Dict[str, Any]:
    async with pool.acquire() as conn:
        if suspended:
            admin_count = await conn.fetchval("SELECT COUNT(*) FROM users WHERE role='admin' AND suspended_at IS NULL")
            current = await conn.fetchrow("SELECT role, suspended_at FROM users WHERE id=$1", user_id)
            if not current:
                raise ValueError("User not found")
            if current["role"] == "admin" and not current["suspended_at"] and admin_count <= 1:
                raise ValueError("At least one active admin account is required")

        row = await conn.fetchrow(
            """
            UPDATE users
            SET suspended_at = CASE WHEN $2 THEN COALESCE(suspended_at, now()) ELSE NULL END
            WHERE id=$1
            RETURNING id, nickname, role, class_level, suspended_at
            """,
            user_id,
            suspended,
        )

    if not row:
        raise ValueError("User not found")
    return public_user(row)


async def delete_user(pool: asyncpg.Pool, user_id: int) -> None:
    async with pool.acquire() as conn:
        async with conn.transaction():
            current = await conn.fetchrow("SELECT role, suspended_at FROM users WHERE id=$1", user_id)
            if not current:
                raise ValueError("User not found")
            if current["role"] == "admin" and not current["suspended_at"]:
                admin_count = await conn.fetchval("SELECT COUNT(*) FROM users WHERE role='admin' AND suspended_at IS NULL")
                if admin_count <= 1:
                    raise ValueError("At least one active admin account is required")
            result = await conn.execute("DELETE FROM users WHERE id=$1", user_id)
            if result.endswith(" 0"):
                raise ValueError("User not found")


async def get_or_create_user(pool: asyncpg.Pool, nickname: str) -> int:
    nickname = normalize_text(nickname)
    async with pool.acquire() as conn:
        return await conn.fetchval(
            """
            INSERT INTO users (nickname)
            VALUES ($1)
            ON CONFLICT (nickname)
            DO UPDATE SET nickname = EXCLUDED.nickname
            RETURNING id
            """,
            nickname,
        )


# ---------------- TOPICS ----------------
async def get_topic_id(pool: asyncpg.Pool, name: str, created_by: Optional[int] = None) -> int:
    name = normalize_text(name or "General")
    async with pool.acquire() as conn:
        async with conn.transaction():
            row_id = await conn.fetchval(
                """
                INSERT INTO topics (name, created_by)
                VALUES ($1, $2)
                ON CONFLICT (name)
                DO UPDATE SET name = EXCLUDED.name
                RETURNING id
                """,
                name,
                created_by,
            )
            await conn.execute("DELETE FROM deleted_topics WHERE lower(name)=lower($1)", name)
            return row_id


async def find_topic_id(pool: asyncpg.Pool, name: str) -> Optional[int]:
    name = normalize_text(name or "")
    if not name:
        return None
    async with pool.acquire() as conn:
        return await conn.fetchval(
            "SELECT id FROM topics WHERE lower(name)=lower($1)",
            name,
        )


async def list_topics(pool: asyncpg.Pool) -> List[Dict[str, Any]]:
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT id, name, created_at
            FROM topics
            ORDER BY lower(name)
            """
        )

    return [{"id": row["id"], "name": row["name"], "created_at": iso(row["created_at"])} for row in rows]


async def get_topic(pool: asyncpg.Pool, topic_id: int) -> Optional[Dict[str, Any]]:
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT id, name, created_at FROM topics WHERE id=$1",
            topic_id,
        )
    if not row:
        return None
    return {"id": row["id"], "name": row["name"], "created_at": iso(row["created_at"])}


async def list_admin_topics(pool: asyncpg.Pool) -> List[Dict[str, Any]]:
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT t.id, t.name, t.created_at,
                   COUNT(DISTINCT qa.id) AS qa_count,
                   COUNT(DISTINCT d.id) AS document_count,
                   COUNT(DISTINCT s.id) AS session_count,
                   COUNT(DISTINCT qh.id) AS attempt_count
            FROM topics t
            LEFT JOIN qa ON qa.topic_id=t.id
            LEFT JOIN subject_documents d ON d.topic_id=t.id
            LEFT JOIN chat_sessions s ON s.topic_id=t.id
            LEFT JOIN quiz_history qh ON qh.topic_id=t.id
            GROUP BY t.id
            ORDER BY lower(t.name)
            """
        )

    return [
        {
            "id": row["id"],
            "name": row["name"],
            "qa_count": row["qa_count"],
            "document_count": row["document_count"],
            "session_count": row["session_count"],
            "attempt_count": row["attempt_count"],
            "created_at": iso(row["created_at"]),
        }
        for row in rows
    ]


async def update_topic(pool: asyncpg.Pool, topic_id: int, name: str) -> Dict[str, Any]:
    name = normalize_text(name)
    if not name:
        raise ValueError("Subject name is required")

    async with pool.acquire() as conn:
        try:
            row = await conn.fetchrow(
                """
                UPDATE topics
                SET name=$2
                WHERE id=$1
                RETURNING id, name, created_at
                """,
                topic_id,
                name,
            )
        except asyncpg.UniqueViolationError as exc:
            raise ValueError("A subject with that name already exists") from exc

    if not row:
        raise ValueError("Subject not found")

    return {"id": row["id"], "name": row["name"], "created_at": iso(row["created_at"])}


async def delete_topic(pool: asyncpg.Pool, topic_id: int):
    async with pool.acquire() as conn:
        async with conn.transaction():
            name = await conn.fetchval("SELECT name FROM topics WHERE id=$1", topic_id)
            if not name:
                raise ValueError("Subject not found")
            if name.lower() == "general":
                raise ValueError("The General subject cannot be deleted")

            # Delete related records first
            await conn.execute("DELETE FROM chat_sessions WHERE topic_id=$1", topic_id)
            await conn.execute("DELETE FROM quiz_history WHERE topic_id=$1", topic_id)
            await conn.execute("DELETE FROM qa WHERE topic_id=$1", topic_id)
            await conn.execute("DELETE FROM subject_documents WHERE topic_id=$1", topic_id)
            # Finally delete the topic
            result = await conn.execute("DELETE FROM topics WHERE id=$1", topic_id)
            if result != "DELETE 1":
                raise ValueError("Subject could not be deleted")
            await conn.execute(
                """
                INSERT INTO deleted_topics (name, deleted_at)
                VALUES ($1, now())
                ON CONFLICT (name)
                DO UPDATE SET deleted_at=EXCLUDED.deleted_at
                """,
                name,
            )


# ---------------- QA LOOKUP / LEARNING ----------------
async def get_answer(pool: asyncpg.Pool, topic_id: int, question: str) -> Tuple[str, bool]:
    question = normalize_text(question)
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT answer
            FROM qa
            WHERE topic_id=$1 AND LOWER(TRIM(question))=LOWER($2)
            """,
            topic_id,
            question,
        )

    if row:
        return row["answer"], True

    return "", False


async def insert_qa(
    pool: asyncpg.Pool,
    topic_id: int,
    question: str,
    answer: str,
    created_by: Optional[int] = None,
    source: str = "admin",
    learned: bool = False,
    overwrite: bool = True,
):
    question = normalize_text(question)
    answer = (answer or "").strip()
    if not question or not answer:
        return

    if overwrite:
        conflict_sql = """
        DO UPDATE SET
            answer = EXCLUDED.answer,
            source = EXCLUDED.source,
            learned = EXCLUDED.learned,
            created_by = COALESCE(EXCLUDED.created_by, qa.created_by),
            updated_at = now()
        """
    else:
        conflict_sql = "DO NOTHING"

    async with pool.acquire() as conn:
        return await conn.fetchval(
            f"""
            INSERT INTO qa (topic_id, question, answer, source, learned, created_by)
            VALUES ($1, $2, $3, $4, $5, $6)
            ON CONFLICT (topic_id, question)
            {conflict_sql}
            RETURNING id
            """,
            topic_id,
            question,
            answer,
            source,
            learned,
            created_by,
        )


async def update_qa_embedding(pool: asyncpg.Pool, qa_id: int, embedding: List[float]):
    if not qa_id or not embedding:
        return
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE qa SET embedding=$2::vector WHERE id=$1",
            qa_id,
            vector_literal(embedding),
        )


async def get_similar_answer(
    pool: asyncpg.Pool,
    topic_id: int,
    embedding: List[float],
    threshold: float = 0.88,
) -> Tuple[str, bool]:
    if not embedding:
        return "", False

    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT answer, 1 - (embedding <=> $2::vector) AS similarity
            FROM qa
            WHERE topic_id=$1 AND embedding IS NOT NULL
            ORDER BY embedding <=> $2::vector
            LIMIT 1
            """,
            topic_id,
            vector_literal(embedding),
        )

    if row and float(row["similarity"] or 0) >= threshold:
        return row["answer"], True
    return "", False


async def list_qa_entries(pool: asyncpg.Pool, topic_id: Optional[int] = None) -> List[Dict[str, Any]]:
    query = """
        SELECT qa.id, qa.topic_id, t.name AS topic, qa.question, qa.answer,
               qa.source, qa.learned, qa.created_at, qa.updated_at,
               u.nickname AS created_by
        FROM qa
        JOIN topics t ON t.id=qa.topic_id
        LEFT JOIN users u ON u.id=qa.created_by
    """
    args = []
    if topic_id:
        query += " WHERE qa.topic_id=$1"
        args.append(topic_id)
    query += " ORDER BY qa.updated_at DESC, qa.id DESC LIMIT 250"

    async with pool.acquire() as conn:
        rows = await conn.fetch(query, *args)

    return [
        {
            "id": row["id"],
            "topic_id": row["topic_id"],
            "topic": row["topic"],
            "question": row["question"],
            "answer": row["answer"],
            "source": row["source"],
            "learned": row["learned"],
            "created_by": row["created_by"],
            "created_at": iso(row["created_at"]),
            "updated_at": iso(row["updated_at"]),
        }
        for row in rows
    ]


async def list_user_questions(pool: asyncpg.Pool, user_id: int) -> List[Dict[str, Any]]:
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT cm.id, cm.content, cm.created_at, s.id AS session_id, s.title AS session_title,
                   COALESCE(t.name, 'General') AS topic
            FROM chat_messages cm
            JOIN chat_sessions s ON s.id=cm.session_id
            LEFT JOIN topics t ON t.id=s.topic_id
            WHERE s.user_id=$1 AND cm.role='user'
            ORDER BY cm.created_at DESC, cm.id DESC
            LIMIT 250
            """,
            user_id,
        )

    return [
        {
            "id": row["id"],
            "question": row["content"],
            "session_id": row["session_id"],
            "session_title": row["session_title"],
            "topic": row["topic"],
            "created_at": iso(row["created_at"]),
        }
        for row in rows
    ]


async def list_user_qa_entries(pool: asyncpg.Pool, user_id: int) -> List[Dict[str, Any]]:
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT qa.id, qa.topic_id, t.name AS topic, qa.question, qa.answer,
                   qa.source, qa.learned, qa.created_at, qa.updated_at
            FROM qa
            JOIN topics t ON t.id=qa.topic_id
            WHERE qa.created_by=$1
            ORDER BY qa.updated_at DESC, qa.id DESC
            LIMIT 250
            """,
            user_id,
        )

    return [
        {
            "id": row["id"],
            "topic_id": row["topic_id"],
            "topic": row["topic"],
            "question": row["question"],
            "answer": row["answer"],
            "source": row["source"],
            "learned": row["learned"],
            "created_at": iso(row["created_at"]),
            "updated_at": iso(row["updated_at"]),
        }
        for row in rows
    ]


async def insert_user_qa_entry(
    pool: asyncpg.Pool,
    user_id: int,
    topic_id: int,
    question: str,
    answer: str,
) -> int:
    question = normalize_text(question)
    answer = (answer or "").strip()
    if not question or not answer:
        raise ValueError("Question and answer are required")

    async with pool.acquire() as conn:
        try:
            return await conn.fetchval(
                """
                INSERT INTO qa (topic_id, question, answer, source, learned, created_by)
                VALUES ($1, $2, $3, 'user', false, $4)
                RETURNING id
                """,
                topic_id,
                question,
                answer,
                user_id,
            )
        except asyncpg.UniqueViolationError as exc:
            raise ValueError("That question already exists for this subject") from exc


async def update_qa_entry(
    pool: asyncpg.Pool,
    qa_id: int,
    topic_id: int,
    question: str,
    answer: str,
    source: str,
    learned: bool,
) -> Dict[str, Any]:
    question = normalize_text(question)
    answer = (answer or "").strip()
    source = normalize_text(source or "admin")
    if not question or not answer:
        raise ValueError("Question and answer are required")

    async with pool.acquire() as conn:
        try:
            row = await conn.fetchrow(
                """
                UPDATE qa
                SET topic_id=$2,
                    question=$3,
                    answer=$4,
                    source=$5,
                    learned=$6,
                    updated_at=now()
                WHERE id=$1
                RETURNING id
                """,
                qa_id,
                topic_id,
                question,
                answer,
                source,
                learned,
            )
        except asyncpg.UniqueViolationError as exc:
            raise ValueError("That question already exists for this subject") from exc

    if not row:
        raise ValueError("Q/A entry not found")

    entries = await list_qa_entries(pool)
    return next(entry for entry in entries if entry["id"] == qa_id)


async def update_user_qa_entry(
    pool: asyncpg.Pool,
    user_id: int,
    qa_id: int,
    topic_id: int,
    question: str,
    answer: str,
) -> Dict[str, Any]:
    question = normalize_text(question)
    answer = (answer or "").strip()
    if not question or not answer:
        raise ValueError("Question and answer are required")

    async with pool.acquire() as conn:
        try:
            row = await conn.fetchrow(
                """
                UPDATE qa
                SET topic_id=$3,
                    question=$4,
                    answer=$5,
                    source=CASE WHEN source='usage' THEN source ELSE 'user' END,
                    updated_at=now()
                WHERE id=$1 AND created_by=$2
                RETURNING id
                """,
                qa_id,
                user_id,
                topic_id,
                question,
                answer,
            )
        except asyncpg.UniqueViolationError as exc:
            raise ValueError("That question already exists for this subject") from exc

    if not row:
        raise ValueError("Q/A entry not found")

    entries = await list_user_qa_entries(pool, user_id)
    return next(entry for entry in entries if entry["id"] == qa_id)


async def delete_qa_entry(pool: asyncpg.Pool, qa_id: int):
    async with pool.acquire() as conn:
        result = await conn.execute("DELETE FROM qa WHERE id=$1", qa_id)
    if result.endswith(" 0"):
        raise ValueError("Q/A entry not found")


async def delete_user_qa_entry(pool: asyncpg.Pool, user_id: int, qa_id: int):
    async with pool.acquire() as conn:
        result = await conn.execute("DELETE FROM qa WHERE id=$1 AND created_by=$2", qa_id, user_id)
    if result.endswith(" 0"):
        raise ValueError("Q/A entry not found")


async def learn_answer(pool: asyncpg.Pool, topic_id: int, question: str, answer: str, user_id: int):
    answer = (answer or "").strip()
    if not answer or answer.startswith(("[Ollama Error]", "[Gemini Error]", "[OpenRouter Error]")):
        return None

    return await insert_qa(
        pool,
        topic_id,
        question,
        answer,
        created_by=user_id,
        source="usage",
        learned=True,
        overwrite=False,
    )


# ---------------- CHAT HISTORY ----------------
async def create_chat_session(
    pool: asyncpg.Pool,
    user_id: int,
    topic_id: Optional[int],
    provider: str,
    title: str = "New Conversation",
) -> int:
    title = normalize_text(title) or "New Conversation"
    async with pool.acquire() as conn:
        return await conn.fetchval(
            """
            INSERT INTO chat_sessions (user_id, topic_id, provider, title)
            VALUES ($1, $2, $3, $4)
            RETURNING id
            """,
            user_id,
            topic_id,
            provider,
            title[:80],
        )


async def ensure_chat_session(
    pool: asyncpg.Pool,
    user_id: int,
    session_id: Optional[int],
    topic_id: Optional[int],
    provider: str,
    first_question: str,
) -> int:
    if session_id:
        async with pool.acquire() as conn:
            existing = await conn.fetchval(
                "SELECT id FROM chat_sessions WHERE id=$1 AND user_id=$2",
                session_id,
                user_id,
            )
        if existing:
            return existing

    title = (normalize_text(first_question) or "New Conversation")[:60]
    return await create_chat_session(pool, user_id, topic_id, provider, title)


async def delete_chat_session(pool: asyncpg.Pool, user_id: int, session_id: int) -> bool:
    async with pool.acquire() as conn:
        result = await conn.execute(
            "DELETE FROM chat_sessions WHERE id=$1 AND user_id=$2",
            session_id,
            user_id,
        )
    return result.endswith(" 0") is False


async def add_chat_message(
    pool: asyncpg.Pool,
    session_id: int,
    role: str,
    content: str,
    provider: Optional[str] = None,
):
    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO chat_messages (session_id, role, content, provider)
            VALUES ($1, $2, $3, $4)
            """,
            session_id,
            role,
            content,
            provider,
        )
        await conn.execute(
            """
            UPDATE chat_sessions
            SET updated_at=now(),
                provider=COALESCE($2, provider)
            WHERE id=$1
            """,
            session_id,
            provider,
        )


async def list_chat_sessions(pool: asyncpg.Pool, user_id: int) -> List[Dict[str, Any]]:
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT s.id, s.title, s.provider, s.created_at, s.updated_at, s.topic_id, t.name AS topic,
                   COUNT(m.id) AS message_count
            FROM chat_sessions s
            LEFT JOIN topics t ON t.id=s.topic_id
            LEFT JOIN chat_messages m ON m.session_id=s.id
            WHERE s.user_id=$1
            GROUP BY s.id, t.name
            ORDER BY s.updated_at DESC
            LIMIT 80
            """,
            user_id,
        )

    return [
        {
            "id": row["id"],
            "title": row["title"],
            "topic_id": row["topic_id"],
            "topic": row["topic"] or "General",
            "provider": row["provider"],
            "message_count": row["message_count"],
            "created_at": iso(row["created_at"]),
            "updated_at": iso(row["updated_at"]),
        }
        for row in rows
    ]


async def get_chat_messages(pool: asyncpg.Pool, user_id: int, session_id: int) -> Optional[Dict[str, Any]]:
    async with pool.acquire() as conn:
        session = await conn.fetchrow(
            """
            SELECT s.id, s.title, s.provider, s.created_at, s.updated_at, s.topic_id, t.name AS topic
            FROM chat_sessions s
            LEFT JOIN topics t ON t.id=s.topic_id
            WHERE s.id=$1 AND s.user_id=$2
            """,
            session_id,
            user_id,
        )
        if not session:
            return None

        rows = await conn.fetch(
            """
            SELECT role, content, provider, created_at
            FROM chat_messages
            WHERE session_id=$1
            ORDER BY created_at ASC, id ASC
            """,
            session_id,
        )

    return {
        "id": session["id"],
        "title": session["title"],
        "topic_id": session["topic_id"],
        "topic": session["topic"] or "General",
        "provider": session["provider"],
        "created_at": iso(session["created_at"]),
        "updated_at": iso(session["updated_at"]),
        "messages": [
            {
                "type": "bot" if row["role"] == "assistant" else row["role"],
                "role": row["role"],
                "text": row["content"],
                "provider": row["provider"],
                "created_at": iso(row["created_at"]),
            }
            for row in rows
        ],
    }


# ---------------- SUBJECT DOCUMENTS ----------------
async def insert_subject_document(
    pool: asyncpg.Pool,
    topic_id: int,
    title: str,
    filename: Optional[str],
    content: str,
    created_by: int,
):
    title = normalize_text(title) or normalize_text(filename or "Study material")
    content = (content or "").strip()
    if not content:
        raise ValueError("Document has no readable text")

    async with pool.acquire() as conn:
        return await conn.fetchval(
            """
            INSERT INTO subject_documents (topic_id, title, filename, content, created_by)
            VALUES ($1, $2, $3, $4, $5)
            RETURNING id
            """,
            topic_id,
            title,
            filename,
            content,
            created_by,
        )


async def upsert_curriculum_document(
    pool: asyncpg.Pool,
    topic_id: int,
    title: str,
    content: str,
    source_url: str,
    grade_level: int,
    curriculum_subject: str,
    created_by: int,
) -> int:
    title = normalize_text(title) or f"Class {grade_level} {curriculum_subject} Curriculum"
    content = (content or "").strip()
    source_url = normalize_text(source_url)
    curriculum_subject = normalize_text(curriculum_subject)
    if not content:
        raise ValueError("Curriculum document has no readable text")

    async with pool.acquire() as conn:
        existing_id = await conn.fetchval(
            """
            SELECT id
            FROM subject_documents
            WHERE topic_id=$1 AND source_url=$2 AND grade_level=$3
            LIMIT 1
            """,
            topic_id,
            source_url,
            grade_level,
        )
        if existing_id:
            await conn.execute(
                """
                UPDATE subject_documents
                SET title=$2,
                    content=$3,
                    curriculum_subject=$4
                WHERE id=$1
                """,
                existing_id,
                title,
                content,
                curriculum_subject,
            )
            return existing_id

        return await conn.fetchval(
            """
            INSERT INTO subject_documents
                (topic_id, title, filename, content, created_by, source_url, grade_level, curriculum_subject)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
            RETURNING id
            """,
            topic_id,
            title,
            source_url.rsplit("/", 1)[-1],
            content,
            created_by,
            source_url,
            grade_level,
            curriculum_subject,
        )


async def replace_subject_document_chunks(
    pool: asyncpg.Pool,
    document_id: int,
    topic_id: int,
    chunks: List[Tuple[str, Optional[List[float]]]],
):
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute("DELETE FROM subject_document_chunks WHERE document_id=$1", document_id)
            for index, (content, embedding) in enumerate(chunks):
                await conn.execute(
                    """
                    INSERT INTO subject_document_chunks
                        (document_id, topic_id, chunk_index, content, embedding)
                    VALUES ($1, $2, $3, $4, $5::vector)
                    ON CONFLICT (document_id, chunk_index)
                    DO UPDATE SET content=EXCLUDED.content, embedding=EXCLUDED.embedding
                    """,
                    document_id,
                    topic_id,
                    index,
                    content,
                    vector_literal(embedding) if embedding else None,
                )


async def list_subject_documents(pool: asyncpg.Pool) -> List[Dict[str, Any]]:
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT d.id, d.topic_id, d.title, d.filename, d.content, d.created_at,
                   t.name AS topic, u.nickname AS created_by
            FROM subject_documents d
            JOIN topics t ON t.id=d.topic_id
            LEFT JOIN users u ON u.id=d.created_by
            ORDER BY d.created_at DESC
            LIMIT 100
            """
        )

    return [
        {
            "id": row["id"],
            "topic_id": row["topic_id"],
            "title": row["title"],
            "filename": row["filename"],
            "content": row["content"],
            "preview": row["content"][:220],
            "topic": row["topic"],
            "created_by": row["created_by"],
            "created_at": iso(row["created_at"]),
        }
        for row in rows
    ]


async def list_user_subject_documents(pool: asyncpg.Pool, user_id: int) -> List[Dict[str, Any]]:
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT d.id, d.topic_id, d.title, d.filename, d.content, d.created_at,
                   t.name AS topic
            FROM subject_documents d
            JOIN topics t ON t.id=d.topic_id
            WHERE d.created_by=$1
            ORDER BY d.created_at DESC
            LIMIT 250
            """,
            user_id,
        )

    return [
        {
            "id": row["id"],
            "topic_id": row["topic_id"],
            "title": row["title"],
            "filename": row["filename"],
            "content": row["content"],
            "preview": row["content"][:220],
            "topic": row["topic"],
            "created_at": iso(row["created_at"]),
        }
        for row in rows
    ]


async def update_subject_document(
    pool: asyncpg.Pool,
    document_id: int,
    topic_id: int,
    title: str,
    content: str,
) -> Dict[str, Any]:
    title = normalize_text(title)
    content = (content or "").strip()
    if not title or not content:
        raise ValueError("Title and content are required")

    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            UPDATE subject_documents
            SET topic_id=$2, title=$3, content=$4
            WHERE id=$1
            RETURNING id
            """,
            document_id,
            topic_id,
            title,
            content,
        )

    if not row:
        raise ValueError("Document not found")

    docs = await list_subject_documents(pool)
    return next(doc for doc in docs if doc["id"] == document_id)


async def update_user_subject_document(
    pool: asyncpg.Pool,
    user_id: int,
    document_id: int,
    topic_id: int,
    title: str,
    content: str,
) -> Dict[str, Any]:
    title = normalize_text(title)
    content = (content or "").strip()
    if not title or not content:
        raise ValueError("Title and content are required")

    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            UPDATE subject_documents
            SET topic_id=$3, title=$4, content=$5
            WHERE id=$1 AND created_by=$2
            RETURNING id
            """,
            document_id,
            user_id,
            topic_id,
            title,
            content,
        )

    if not row:
        raise ValueError("Material not found")

    docs = await list_user_subject_documents(pool, user_id)
    return next(doc for doc in docs if doc["id"] == document_id)


async def delete_subject_document(pool: asyncpg.Pool, document_id: int):
    async with pool.acquire() as conn:
        result = await conn.execute("DELETE FROM subject_documents WHERE id=$1", document_id)
    if result.endswith(" 0"):
        raise ValueError("Document not found")


async def delete_user_subject_document(pool: asyncpg.Pool, user_id: int, document_id: int):
    async with pool.acquire() as conn:
        result = await conn.execute(
            "DELETE FROM subject_documents WHERE id=$1 AND created_by=$2",
            document_id,
            user_id,
        )
    if result.endswith(" 0"):
        raise ValueError("Material not found")


async def get_user_topic_study_context(
    pool: asyncpg.Pool,
    user_id: int,
    topic_id: int,
) -> Dict[str, Any]:
    topic = await get_topic(pool, topic_id)
    if not topic:
        raise ValueError("Subject not found")

    async with pool.acquire() as conn:
        chat_rows = await conn.fetch(
            """
            SELECT s.id AS session_id, s.title, s.updated_at, cm.role, cm.content, cm.created_at
            FROM chat_sessions s
            JOIN chat_messages cm ON cm.session_id=s.id
            WHERE s.user_id=$1 AND s.topic_id=$2
            ORDER BY s.updated_at DESC, cm.created_at ASC, cm.id ASC
            LIMIT 180
            """,
            user_id,
            topic_id,
        )
        qa_rows = await conn.fetch(
            """
            SELECT question, answer, source, learned, updated_at
            FROM qa
            WHERE created_by=$1 AND topic_id=$2
            ORDER BY updated_at DESC, id DESC
            LIMIT 80
            """,
            user_id,
            topic_id,
        )
        personal_doc_rows = await conn.fetch(
            """
            SELECT title, filename, content, created_at
            FROM subject_documents
            WHERE created_by=$1 AND topic_id=$2
            ORDER BY created_at DESC, id DESC
            LIMIT 40
            """,
            user_id,
            topic_id,
        )
        library_doc_rows = await conn.fetch(
            """
            SELECT title, filename, content, created_at
            FROM subject_documents
            WHERE topic_id=$1 AND (created_by IS NULL OR created_by<>$2)
            ORDER BY created_at DESC, id DESC
            LIMIT 12
            """,
            topic_id,
            user_id,
        )

    sessions: Dict[int, Dict[str, Any]] = {}
    for row in chat_rows:
        session = sessions.setdefault(
            row["session_id"],
            {
                "id": row["session_id"],
                "title": row["title"],
                "updated_at": iso(row["updated_at"]),
                "messages": [],
            },
        )
        session["messages"].append(
            {
                "role": row["role"],
                "content": row["content"],
                "created_at": iso(row["created_at"]),
            }
        )

    return {
        "topic": topic,
        "sessions": list(sessions.values()),
        "qa": [
            {
                "question": row["question"],
                "answer": row["answer"],
                "source": row["source"],
                "learned": row["learned"],
                "updated_at": iso(row["updated_at"]),
            }
            for row in qa_rows
        ],
        "personal_documents": [
            {
                "title": row["title"],
                "filename": row["filename"],
                "content": row["content"],
                "created_at": iso(row["created_at"]),
            }
            for row in personal_doc_rows
        ],
        "library_documents": [
            {
                "title": row["title"],
                "filename": row["filename"],
                "content": row["content"],
                "created_at": iso(row["created_at"]),
            }
            for row in library_doc_rows
        ],
    }


async def get_topic_documents_context(pool: asyncpg.Pool, topic_id: int, limit: int = 3) -> str:
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT title, content
            FROM subject_documents
            WHERE topic_id=$1
            ORDER BY created_at DESC
            LIMIT $2
            """,
            topic_id,
            limit,
        )

    snippets = []
    total_chars = 0
    for row in rows:
        content = row["content"].strip()
        if not content:
            continue
        excerpt = content[:2200]
        total_chars += len(excerpt)
        snippets.append(f"Source: {row['title']}\n{excerpt}")
        if total_chars >= 5500:
            break

    return "\n\n---\n\n".join(snippets)


async def get_topic_vector_context(
    pool: asyncpg.Pool,
    topic_id: int,
    embedding: List[float],
    limit: int = 3,
) -> str:
    if not embedding:
        return ""

    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT d.title, c.content, 1 - (c.embedding <=> $2::vector) AS similarity
            FROM subject_document_chunks c
            JOIN subject_documents d ON d.id=c.document_id
            WHERE c.topic_id=$1 AND c.embedding IS NOT NULL
            ORDER BY c.embedding <=> $2::vector
            LIMIT $3
            """,
            topic_id,
            vector_literal(embedding),
            limit,
        )

    snippets = []
    for row in rows:
        snippets.append(
            f"Source: {row['title']} (semantic match {float(row['similarity'] or 0):.2f})\n{row['content'].strip()}"
        )
    return "\n\n---\n\n".join(snippets)


# ---------------- ADMIN STATS ----------------
async def get_admin_stats(pool: asyncpg.Pool) -> Dict[str, Any]:
    async with pool.acquire() as conn:
        totals = await conn.fetchrow(
            """
            SELECT
                (SELECT COUNT(*) FROM users WHERE password_hash IS NOT NULL) AS users,
                (SELECT COUNT(*) FROM chat_sessions) AS sessions,
                (SELECT COUNT(*) FROM chat_messages) AS messages,
                (SELECT COUNT(*) FROM topics) AS topics,
                (SELECT COUNT(*) FROM qa) AS qa_entries,
                (SELECT COUNT(*) FROM qa WHERE learned=true) AS learned_entries,
                (SELECT COUNT(*) FROM subject_documents) AS documents,
                (SELECT COUNT(*) FROM quiz_history) AS attempts
            """
        )

        provider_rows = await conn.fetch(
            """
            SELECT COALESCE(provider, 'unknown') AS provider, COUNT(*) AS count
            FROM chat_messages
            WHERE role='assistant'
            GROUP BY COALESCE(provider, 'unknown')
            ORDER BY count DESC
            """
        )

        topic_rows = await conn.fetch(
            """
            SELECT COALESCE(t.name, 'General') AS topic, COUNT(s.id) AS sessions
            FROM chat_sessions s
            LEFT JOIN topics t ON t.id=s.topic_id
            GROUP BY COALESCE(t.name, 'General')
            ORDER BY sessions DESC
            LIMIT 8
            """
        )

        daily_rows = await conn.fetch(
            """
            SELECT date_trunc('day', created_at) AS day, COUNT(*) AS messages
            FROM chat_messages
            WHERE created_at >= now() - interval '14 days'
            GROUP BY day
            ORDER BY day DESC
            """
        )

        recent_rows = await conn.fetch(
            """
            SELECT cm.content, cm.created_at, u.nickname, t.name AS topic
            FROM chat_messages cm
            JOIN chat_sessions s ON s.id=cm.session_id
            JOIN users u ON u.id=s.user_id
            LEFT JOIN topics t ON t.id=s.topic_id
            WHERE cm.role='user'
            ORDER BY cm.created_at DESC
            LIMIT 12
            """
        )

    return {
        "totals": dict(totals),
        "providers": [{"provider": row["provider"], "count": row["count"]} for row in provider_rows],
        "topics": [{"topic": row["topic"], "sessions": row["sessions"]} for row in topic_rows],
        "daily": [{"day": iso(row["day"]), "messages": row["messages"]} for row in daily_rows],
        "recent_questions": [
            {
                "question": row["content"],
                "nickname": row["nickname"],
                "topic": row["topic"] or "General",
                "created_at": iso(row["created_at"]),
            }
            for row in recent_rows
        ],
    }


# ---------------- LOG HISTORY ----------------
async def log_attempt(pool: asyncpg.Pool, user_id: int, topic_id: int, question: str, correct: bool):
    question = normalize_text(question)
    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO quiz_history (user_id, topic_id, question, correct)
            VALUES ($1, $2, $3, $4)
            """,
            user_id,
            topic_id,
            question,
            correct,
        )
