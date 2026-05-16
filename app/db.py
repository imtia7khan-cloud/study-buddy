import os
import asyncpg
from dotenv import load_dotenv

load_dotenv()
VECTOR_DIMENSIONS = int(os.getenv("OPENROUTER_EMBEDDING_DIMENSIONS", "1536"))

REQUIRED_DB_VARS = (
    "POSTGRES_USER",
    "POSTGRES_PASSWORD",
    "POSTGRES_HOST",
    "POSTGRES_PORT",
    "POSTGRES_DB",
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id SERIAL PRIMARY KEY,
    nickname TEXT NOT NULL UNIQUE,
    password_hash TEXT,
    role TEXT NOT NULL DEFAULT 'student',
    class_level INTEGER,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT now(),
    last_login_at TIMESTAMP WITH TIME ZONE,
    suspended_at TIMESTAMP WITH TIME ZONE
);

ALTER TABLE users ADD COLUMN IF NOT EXISTS password_hash TEXT;
ALTER TABLE users ADD COLUMN IF NOT EXISTS role TEXT NOT NULL DEFAULT 'student';
ALTER TABLE users ADD COLUMN IF NOT EXISTS class_level INTEGER;
ALTER TABLE users ADD COLUMN IF NOT EXISTS created_at TIMESTAMP WITH TIME ZONE DEFAULT now();
ALTER TABLE users ADD COLUMN IF NOT EXISTS last_login_at TIMESTAMP WITH TIME ZONE;
ALTER TABLE users ADD COLUMN IF NOT EXISTS suspended_at TIMESTAMP WITH TIME ZONE;

CREATE TABLE IF NOT EXISTS topics (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    created_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT now()
);

ALTER TABLE topics ADD COLUMN IF NOT EXISTS created_by INTEGER REFERENCES users(id) ON DELETE SET NULL;
ALTER TABLE topics ADD COLUMN IF NOT EXISTS created_at TIMESTAMP WITH TIME ZONE DEFAULT now();

CREATE TABLE IF NOT EXISTS deleted_topics (
    name TEXT PRIMARY KEY,
    deleted_at TIMESTAMP WITH TIME ZONE DEFAULT now()
);

CREATE TABLE IF NOT EXISTS qa (
    id SERIAL PRIMARY KEY,
    topic_id INTEGER REFERENCES topics(id) ON DELETE CASCADE,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'admin',
    learned BOOLEAN NOT NULL DEFAULT false,
    created_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT now(),
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT now(),
    UNIQUE(topic_id, question)
);

ALTER TABLE qa ADD COLUMN IF NOT EXISTS source TEXT NOT NULL DEFAULT 'admin';
ALTER TABLE qa ADD COLUMN IF NOT EXISTS learned BOOLEAN NOT NULL DEFAULT false;
ALTER TABLE qa ADD COLUMN IF NOT EXISTS created_by INTEGER REFERENCES users(id) ON DELETE SET NULL;
ALTER TABLE qa ADD COLUMN IF NOT EXISTS created_at TIMESTAMP WITH TIME ZONE DEFAULT now();
ALTER TABLE qa ADD COLUMN IF NOT EXISTS updated_at TIMESTAMP WITH TIME ZONE DEFAULT now();

CREATE TABLE IF NOT EXISTS quiz_history (
    id SERIAL PRIMARY KEY,
    user_id INTEGER REFERENCES users(id) ON DELETE CASCADE,
    topic_id INTEGER REFERENCES topics(id) ON DELETE CASCADE,
    question TEXT NOT NULL,
    correct BOOLEAN NOT NULL,
    asked_at TIMESTAMP WITH TIME ZONE DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chat_sessions (
    id SERIAL PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    topic_id INTEGER REFERENCES topics(id) ON DELETE SET NULL,
    title TEXT NOT NULL DEFAULT 'New Conversation',
    provider TEXT NOT NULL DEFAULT 'openrouter',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT now(),
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT now()
);

ALTER TABLE chat_sessions ALTER COLUMN provider SET DEFAULT 'openrouter';

CREATE INDEX IF NOT EXISTS idx_chat_sessions_user_updated
ON chat_sessions(user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS chat_messages (
    id SERIAL PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content TEXT NOT NULL,
    provider TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_chat_messages_session_created
ON chat_messages(session_id, created_at ASC);

CREATE TABLE IF NOT EXISTS subject_documents (
    id SERIAL PRIMARY KEY,
    topic_id INTEGER NOT NULL REFERENCES topics(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    filename TEXT,
    content TEXT NOT NULL,
    created_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
    source_url TEXT,
    grade_level INTEGER,
    curriculum_subject TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT now()
);

ALTER TABLE subject_documents ADD COLUMN IF NOT EXISTS source_url TEXT;
ALTER TABLE subject_documents ADD COLUMN IF NOT EXISTS grade_level INTEGER;
ALTER TABLE subject_documents ADD COLUMN IF NOT EXISTS curriculum_subject TEXT;

CREATE INDEX IF NOT EXISTS idx_subject_documents_topic_created
ON subject_documents(topic_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_subject_documents_source_url
ON subject_documents(source_url);

INSERT INTO topics (name)
SELECT seed.name
FROM (
    VALUES
    ('General'),
    ('U.S. History'),
    ('Fractions'),
    ('Scientific Method')
) AS seed(name)
WHERE NOT EXISTS (
    SELECT 1
    FROM deleted_topics deleted
    WHERE lower(deleted.name)=lower(seed.name)
)
ON CONFLICT (name) DO NOTHING;

INSERT INTO qa (topic_id, question, answer, source)
SELECT t.id, q.question, q.answer, 'seed'
FROM (
    VALUES
    ('U.S. History', 'Who wrote the Declaration of Independence?', 'Thomas Jefferson'),
    ('U.S. History', 'What year did the Civil War end?', '1865'),
    ('Fractions', 'What is 3/4 + 1/8?', '7/8'),
    ('Fractions', 'Simplify 12/16.', '3/4'),
    ('Scientific Method', 'What are the steps of the scientific method?', 'Ask a question, form a hypothesis, conduct an experiment, analyze results, and draw a conclusion.')
) AS q(topic, question, answer)
JOIN topics t ON t.name=q.topic
ON CONFLICT (topic_id, question) DO NOTHING;
"""

VECTOR_SCHEMA_SQL = f"""
CREATE EXTENSION IF NOT EXISTS vector;

ALTER TABLE qa ADD COLUMN IF NOT EXISTS embedding vector({VECTOR_DIMENSIONS});

CREATE INDEX IF NOT EXISTS idx_qa_embedding
ON qa USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 100)
WHERE embedding IS NOT NULL;

CREATE TABLE IF NOT EXISTS subject_document_chunks (
    id SERIAL PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES subject_documents(id) ON DELETE CASCADE,
    topic_id INTEGER NOT NULL REFERENCES topics(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    embedding vector({VECTOR_DIMENSIONS}),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT now(),
    UNIQUE(document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_subject_document_chunks_topic
ON subject_document_chunks(topic_id);

CREATE INDEX IF NOT EXISTS idx_subject_document_chunks_embedding
ON subject_document_chunks USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 100)
WHERE embedding IS NOT NULL;
"""


def get_db_url() -> str:
    missing = [name for name in REQUIRED_DB_VARS if not os.getenv(name)]
    if missing:
        raise RuntimeError(f"Missing database environment variables: {', '.join(missing)}")

    return (
        f"postgresql://{os.getenv('POSTGRES_USER')}:{os.getenv('POSTGRES_PASSWORD')}"
        f"@{os.getenv('POSTGRES_HOST')}:{os.getenv('POSTGRES_PORT')}/{os.getenv('POSTGRES_DB')}"
    )

async def get_pool():
    return await asyncpg.create_pool(dsn=get_db_url(), min_size=1, max_size=10)


async def init_schema(pool: asyncpg.Pool):
    async with pool.acquire() as conn:
        await conn.execute(SCHEMA_SQL)


async def init_vector_schema(pool: asyncpg.Pool) -> bool:
    async with pool.acquire() as conn:
        try:
            await conn.execute(VECTOR_SCHEMA_SQL)
            return True
        except asyncpg.PostgresError as exc:
            print(f"pgvector unavailable; semantic search disabled: {exc}")
            return False
