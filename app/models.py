from pydantic import BaseModel
from typing import Optional

class QuestionRequest(BaseModel):
    topic: str
    question: str
    provider: Optional[str] = "gemini"
    session_id: Optional[int] = None
    language: Optional[str] = "auto"

class AuthRequest(BaseModel):
    nickname: str
    password: str
    class_level: Optional[int] = None

class UserProfileUpdate(BaseModel):
    class_level: int

class SessionCreate(BaseModel):
    topic: Optional[str] = "General"
    provider: Optional[str] = "gemini"
    title: Optional[str] = "New Conversation"

class AnswerResponse(BaseModel):
    answer: str
    confidence: Optional[float] = None   # from LLM (optional)
    correct: bool

class Topic(BaseModel):
    name: str

class TopicUpdate(BaseModel):
    name: str

class AdminUserUpdate(BaseModel):
    role: Optional[str] = None
    suspended: Optional[bool] = None

class AdminPasswordUpdate(BaseModel):
    password: str

class DocumentCreate(BaseModel):
    topic: str
    title: str
    content: str

class DocumentUpdate(BaseModel):
    topic_id: int
    title: str
    content: str

class UserDocumentCreate(BaseModel):
    topic_id: int
    title: str
    content: str

class NewQAPair(BaseModel):
    topic: str
    question: str
    answer: str

class QAPairUpdate(BaseModel):
    topic_id: int
    question: str
    answer: str
    source: Optional[str] = "admin"
    learned: Optional[bool] = False

class UserQAPairCreate(BaseModel):
    topic_id: int
    question: str
    answer: str

class HandoutRequest(BaseModel):
    topic_id: int
    language: Optional[str] = "auto"

class ChatHandoutRequest(BaseModel):
    session_id: int
    language: Optional[str] = "auto"

class CurriculumCrawlRequest(BaseModel):
    source_url: Optional[str] = None
    min_class: int = 6
    max_class: int = 12
    max_documents: int = 30
    dry_run: bool = False
