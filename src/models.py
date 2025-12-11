from datetime import datetime
from enum import Enum
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, field_validator

class QueryStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CALLBACK_SENT = "callback_sent"

class AgentType(str, Enum):
    RETRIEVER = "retriever"
    RESPONDER = "responder"
    MEMORY = "memory"
    GUARDRAIL = "guardrail"
    ORCHESTRATOR = "orchestrator"

class QueryRequest(BaseModel):
    user_id: str = Field(
        ...,
        min_length=1,
        max_length=100,
        description="User identifier",
        examples=["user_123", "cliente_456"]
    )
    query: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="User query about products",
        examples=[
            "¿Cuál es el mejor smartphone para fotografía?",
            "¿Tienen laptops con más de 16GB de RAM?"
        ]
    )
    conversation_id: str | None = Field(
        default=None,
        description="Conversation ID to maintain context"
    )
    callback_url: str | None = Field(
        default=None,
        description="Custom callback URL"
    )

    @field_validator("query")
    @classmethod
    def query_not_empty_spaces(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("La query no puede estar vacía o contener solo espacios")
        return v.strip()

class CallbackPayload(BaseModel):
    request_id: UUID = Field(
        description="Request identifier"
    )
    conversation_id: str | None = Field(
        default=None,
        description="Conversation ID"
    )
    user_id: str = Field(
        description="User identifier"
    )
    query: str = Field(
        description="Original user query"
    )
    response: str = Field(
        description="System response"
    )
    sources: list[str] = Field(
        default_factory=list,
        description="IDs of documents used for response"
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence (0-1)"
    )
    status: QueryStatus = Field(
        description="Final query status"
    )
    processing_time_ms: int = Field(
        ge=0,
        description="Processing time (ms)"
    )
    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="Response timestamp"
    )

class QueryResponse(BaseModel):
    request_id: UUID = Field(
        default_factory=uuid4,
        description="Request identifier"
    )
    status: QueryStatus = Field(
        default=QueryStatus.PENDING,
        description="Initial status"
    )
    message: str = Field(
        default="Query recibida y en cola para procesamiento",
        description="Status message"
    )
    estimated_time_seconds: int = Field(
        default=5,
        ge=1,
        description="Estimated processing time (s)"
    )

class HealthResponse(BaseModel):
    status: str = Field(
        default="healthy",
        description="Service status"
    )
    version: str = Field(
        description="App version"
    )
    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="Health check timestamp"
    )
    components: dict[str, str] = Field(
        default_factory=dict,
        description="Internal components status"
    )

class Document(BaseModel):
    id: str = Field(
        description="Document identifier"
    )
    content: str = Field(
        description="Text content"
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata"
    )
    embedding: list[float] | None = Field(
        default=None,
        description="Document embedding vector"
    )

class RetrievalResult(BaseModel):
    document: Document = Field(
        description="Retrieved document"
    )
    score: float = Field(
        ge=0.0,
        le=1.0,
        description="Similarity score"
    )
    rank: int = Field(
        ge=1,
        description="Result ranking position"
    )

class ConversationMessage(BaseModel):
    role: str = Field(
        description="Message role ('user' or 'assistant')"
    )
    content: str = Field(
        description="Message content"
    )
    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="Message timestamp"
    )

class ConversationContext(BaseModel):
    conversation_id: str = Field(
        description="Conversation ID"
    )
    user_id: str = Field(
        description="User"
    )
    messages: list[ConversationMessage] = Field(
        default_factory=list,
        description="Conversation history"
    )
    created_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="Conversation created"
    )
    updated_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="Last update"
    )

class AgentResponse(BaseModel):
    agent_type: AgentType = Field(
        description="Agent type"
    )
    success: bool = Field(
        description="Operation success"
    )
    data: Any = Field(
        description="Agent response data"
    )
    error: str | None = Field(
        default=None,
        description="Error message"
    )
    processing_time_ms: int = Field(
        ge=0,
        description="Processing time (ms)"
    )
