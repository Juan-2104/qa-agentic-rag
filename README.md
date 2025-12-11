# QA Agentic RAG

Product question answering system using a multi-agent RAG architecture, designed for use cases similar to WhatsApp messaging.

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

---

## Contents

- [What does it solve?](#what-does-it-solve)
- [Architecture](#architecture)
- [Technologies](#technologies)
- [Installation](#installation)
- [Usage](#usage)
- [API Reference](#api-reference)
- [Testing](#testing)
- [Docker](#docker)
- [Project Structure](#project-structure)
- [Guardrail Agent](#guardrail-agent)
- [Design Decisions](#design-decisions)
- [Configuration](#configuration)
- [Metrics & Monitoring](#metrics--monitoring)
- [API Security](#api-security)

---

## What does it solve?

Answers product-related questions based on a document corpus, without fabricating information. Simulates a WhatsApp-like chatbot:

1. Receives user questions.
2. Searches for relevant documents using semantic search.
3. Generates answers based on found documents.
4. Notifies results via callback/webhook.

**Restriction:**  
All answers are grounded on the document corpus. No invented responses.

---

## Architecture

### RAG Multi-Agent Pipeline

```
Client (e.g. WhatsApp, app, curl)
    |
    | POST /query or POST /query/stream
    v
FastAPI (validation, optional API key, immediate request_id)
    |
    |-- STREAM PATH -------------┐
    |                            |
    |-- QUEUE PATH --------------┤
    |   (enqueue, asyncio.queue) |
    |                            |
    |   (workers process queue)  |
    |                            |
    └----------------------------┘
    |
    v
ORCHESTRATOR 
    |
    |-- GUARDRAIL AGENT (request validation, safety, intent classification)
    |-- MEMORY AGENT (chat history)
    |-- RETRIEVER AGENT (semantic search, retrieve docs)
    |-- RESPONDER AGENT (LLM answer with context)
    |-- GUARDRAIL AGENT (output validation, PII)
    |
    v
VECTOR STORE (ChromaDB)
    |
    |-- STREAM PATH  --> SSE stream to client
    |
    |-- QUEUE PATH   --> Callback webhook (final answer, sources, confidence)
```

### Flow Details

#### Async Flow (POST /query)

1. User sends question (POST /query)
2. Request validated (Pydantic)
3. Optional API key authentication
4. Queued in asyncio.Queue
5. Guardrail agent validates request (length, URLs, prompt injection, crisis detection, intent)
6. Memory agent gets conversation context
7. Query is expanded if needed with conversation history
8. Retriever finds relevant documents with ChromaDB
9. Responder generates answer using context and documents
10. Guardrail validates response (detects PII, removes prompt leakage, truncates if needed)
11. Memory agent saves new interaction
12. Triggers callback to client webhook

#### Streaming Flow (POST /query/stream)

1. User sends question (POST /query/stream)
2. Request validated (Pydantic)
3. Optional API key authentication
4. Direct processing (no queue): Guardrail, Memory, Retriever, Responder (SSE stream)
5. Guardrail validates completed response
6. Memory agent saves interaction
7. Final metadata sent to client ([DONE] with sources and confidence)

---

## Technologies

| Component      | Technology             | Use                        |
|----------------|-----------------------|----------------------------|
| Web Framework  | FastAPI               | Async API, validation, SSE |
| Validation     | Pydantic v2           | Type hints, model checks   |
| Vector Store   | ChromaDB              | Fast, local, simple        |
| Embeddings     | Sentence Transformers | Free, offline              |
| LLM            | OpenAI/Anthropic      | Answer generation          |
| Guardrail      | LLM + regex           | Safety, intent detection   |
| HTTP Client    | httpx                 | Async REST                 |
| Testing        | pytest + pytest-asyncio| Async code test support    |
| Logging        | structlog             | JSON logs                  |
| Containers     | Docker + Compose      | Deployment                 |

---

## Installation

Requirements:

- Python 3.11 - 3.12
- pip or poetry
- Docker (optional)

### Local setup

```bash
git clone https://github.com/tu-usuario/qa-agentic-rag.git
cd qa-agentic-rag

python -m venv venv
# Windows
venv\Scripts\activate
# Linux/macOS
source venv/bin/activate

pip install -r requirements.txt

cp env.example .env
# Edit .env for API keys

python main.py
```

### Docker

```bash
docker-compose up -d
docker-compose logs -f api
docker-compose logs -f webhook
```

---

## Usage

### Example (curl)

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "usuario_123",
    "query": "¿Cuál es el mejor smartphone para fotografía?"
  }'
```

Immediate response:

```json
{
  "request_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "pending",
  "message": "Query recibida y en cola para procesamiento",
  "estimated_time_seconds": 5
}
```

### Example (Python client)

```python
import httpx
import asyncio

async def ask_question():
    async with httpx.AsyncClient() as client:
        response = await client.post(
            "http://localhost:8000/query",
            json={
                "user_id": "user_123",
                "query": "¿Tienen laptops con 16GB de RAM?"
            }
        )
        print(response.json())

asyncio.run(ask_question())
```

### Demo

```bash
python scripts/demo.py
python scripts/demo.py --query "¿Qué auriculares me recomiendas?"
python scripts/demo.py --conversation
python scripts/demo.py --stats
```

---

## API Reference

### POST /query

Request:

| Field            | Type   | Required | Description                         |
|------------------|--------|----------|-------------------------------------|
| `user_id`        | string | yes      | User ID                             |
| `query`          | string | yes      | Question (3-1000 chars)             |
| `conversation_id`| string | no       | Conversation ID                     |
| `callback_url`   | string | no       | Callback URL                        |

Response (202):

```json
{
  "request_id": "uuid",
  "status": "pending",
  "message": "Query recibida y en cola para procesamiento",
  "estimated_time_seconds": 5
}
```

### Callback

POST to `callback_url`:

```json
{
  "request_id": "uuid",
  "user_id": "string",
  "query": "string",
  "response": "string",
  "sources": ["PROD-001", "PROD-002"],
  "confidence": 0.85,
  "status": "completed",
  "processing_time_ms": 1234,
  "timestamp": "2024-01-15T10:30:00Z"
}
```

### POST /query/stream

Processes a question and returns answer in real time using Server-Sent Events (SSE). Does not use the queue.

Request:

| Field            | Type   | Required | Description                |
|------------------|--------|----------|----------------------------|
| `user_id`        | string | yes      | User ID                    |
| `query`          | string | yes      | Question (3-1000 chars)    |
| `conversation_id`| string | no       | Conversation ID            |

Response (200, text/event-stream):

Example:

```
data: token1

data: token2

...

data: [DONE] sources=['PROD-001', 'PROD-003'] confidence=0.85
```

Notes:
- Tokens are streamed as they are generated.
- Final message with `[DONE]` includes metadata.
- Error: `data: ERROR: <message>`
- Follows same validation as `/query`.
- Suited for real-time chat UIs.

### GET /health

```json
{
  "status": "healthy",
  "version": "1.0.0",
  "timestamp": "2024-01-15T10:30:00Z",
  "components": {
    "orchestrator": "healthy",
    "queue": "healthy",
    "callback_service": "healthy"
  }
}
```

### GET /stats

```json
{
  "version": "1.0.0",
  "queue": {
    "queue_size": 0,
    "max_size": 100,
    "worker_count": 2,
    "processed_count": 42,
    "avg_processing_time_ms": 1500
  },
  "orchestrator": {
    "memory": {
      "active_conversations": 5,
      "total_messages": 23
    }
  }
}
```

---

## Testing

```bash
pytest
pytest -v
pytest --cov=src --cov-report=html

pytest tests/test_validation.py
pytest tests/test_retrieval.py
pytest tests/test_flow.py
```

Test files:

- test_validation.py: Input/model validation and endpoints
- test_guardrail.py: Guardrail and intent/security validation
- test_retrieval.py: Semantic search and vector store
- test_flow.py: Full pipeline flow

---

## Docker

### Development

```bash
docker-compose up -d
docker-compose logs -f
docker-compose up -d --build
docker-compose down
```

### Production

```bash
docker build -t qa-agentic-rag:latest .
docker run -d \
  -p 8000:8000 \
  -e OPENAI_API_KEY=sk-xxx \
  -e CALLBACK_URL=https://your-webhook.com/callback \
  qa-agentic-rag:latest
```

---

## Project Structure

```
qa-agentic-rag/
├── main.py              
├── requirements.txt     
├── env.example          
├── Dockerfile           
├── docker-compose.yml   
├── pytest.ini           
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── logger.py
│   ├── models.py
│   ├── vector_store.py
│   ├── queue.py
│   ├── callback.py
│   ├── api.py
│   │
│   └── agents/
│       ├── __init__.py
│       ├── base.py
│       ├── guardrail.py
│       ├── retriever.py
│       ├── responder.py
│       ├── memory.py
│       └── orchestrator.py
│
├── data/
│   └── products/
│       ├── product_001.json
│       ├── product_002.json
│       └── ...
│
├── tests/
│   ├── conftest.py
│   ├── test_validation.py
│   ├── test_guardrail.py
│   ├── test_retrieval.py
│   └── test_flow.py
│
└── scripts/
    ├── demo.py
    └── test_api.sh
```

---

## Guardrail Agent

The guardrail agent validates both input queries and generated answers to guarantee safety and relevance.

### Query validation

1. **Basic validation:**
   - Min length 2, max 1000 characters
   - Blocked URLs

2. **Security:**
   - Detects prompt injection (jailbreak, roleplay, etc)
   - Crisis pattern detection (suicide, self-harm). Replies with help-line info if needed.

3. **Intent classification:**
   - PRODUCT: Tech product questions
   - GREETING: Greetings/goodbye
   - OFFTOPIC: Unrelated topics
   - UNCLEAR: Intention not clear

   Uses LLM if available, otherwise keyword fallback.

### Answer validation

1. **Sensitive info:**
   - Email detection
   - Credit card numbers detection
   - SSN detection
   - URLs (except as needed)

2. **Security**
   - Remove system prompt leakage
   - Truncate if exceeds 2000 chars

3. **Content**
   - Non-empty answer
   - Valid format

### Pipeline integration

Guardrail runs:
1. Before processing the query (see orchestrator.py)
2. After generating the answer (see orchestrator.py)

On validation failure, the system returns an error and does not continue or discards the generated answer.

---

## Design Decisions

### Multi-Agent Architecture

| Benefit                  | Description                       |
|--------------------------|-----------------------------------|
| Separation of concerns   | Each agent handles a specific task|
| Testability              | Agents are unit-testable          |
| Extensibility            | Add/replace agents easily         |
| Debugging                | Logging per agent                 |
| Scalability              | Agents can scale independently    |

### Guardrail Agent

- Input and output validation for safety
- Intent classification via LLM (fallback: keywords)
- Crisis detection returns external help resources
- Prevents leaking of PII

### Async Queue vs Sync Processing

- API is decoupled from backend processing
- Handles load spikes gracefully
- Non-blocking for clients

### ChromaDB

- Fast, embedded, easy setup for this use case
- No external service fee

### Sentence Transformers

- Free/offline local embeddings
- Better privacy and speed for small corpora

### Mocked LLM in Dev

- Allows development and testing without API key or cost
- All tests run locally

---

## Configuration

| Variable           | Default         | Description                              |
|--------------------|----------------|------------------------------------------|
| OPENAI_API_KEY     | -              | OpenAI API Key (answer/guardrail)        |
| ANTHROPIC_API_KEY  | -              | Anthropic API Key                        |
| LLM_PROVIDER       | openai         | LLM provider                             |
| LLM_MODEL          | gpt-3.5-turbo  | LLM model                                |
| LLM_TEMPERATURE    | 0.1            | LLM sampling temperature                 |
| RETRIEVER_TOP_K    | 3              | Number of docs retrieved                 |
| SIMILARITY_THRESHOLD| 0.5           | Min similarity for retrieval             |
| CALLBACK_URL       | localhost:8001 | Callback webhook URL                     |
| API_KEY            | -              | API key (header X-API-Key, optional)     |
| API_PORT           | 8000           | API server port                          |
| DEBUG_MODE         | false          | Debug mode enabled                       |
| LOG_LEVEL          | INFO           | Log level                                |
| WORKER_COUNT       | 2              | Number of async workers                  |
| MAX_QUEUE_SIZE     | 100            | Max queue size                           |

---

## Metrics & Monitoring

Example structured log:

```json
{
  "event": "query processed",
  "level": "info",
  "timestamp": "2024-01-15T10:30:00Z",
  "request_id": "uuid",
  "processing_time_ms": 1234,
  "sources_count": 3,
  "confidence": 0.85
}
```

- Health endpoint: `/health`
- Stats endpoint: `/stats`

---

## Development Time

Total development time: **~4-5 hours**

### Time Breakdown

#### Core Features (~3 hours)
- **Project setup & architecture** (20 min)
  - Repository structure, configuration, base classes
  - Pydantic models, settings management
- **Vector Store & Retrieval** (30 min)
  - ChromaDB integration
  - Sentence Transformers embeddings
  - Document loading and indexing
  - Retriever agent implementation
- **API & Queue System** (45 min)
  - FastAPI endpoints (POST /query, GET /health, GET /stats)
  - Async queue with worker pattern
  - Request/response models
- **Responder Agent** (25 min)
  - OpenAI/Anthropic integration
  - Prompt engineering for WhatsApp-style responses
  - Context building from documents
- **Callback Service** (15 min)
  - HTTP callback implementation
  - Retry logic with exponential backoff
- **Orchestrator** (20 min)
  - Agent coordination
  - Pipeline flow implementation
- **Product Data** (15 min)
  - 10 product JSON files creation
  - Metadata design (specs, pricing, reviews)
- **Basic Testing & Docker** (30 min)
  - Initial test suite setup
  - Dockerfile and docker-compose

#### Advanced Features (+1-2 hours extra)
- **Guardrail Agent** (30 min)
  - Security patterns (injection, URLs, PII)
  - Crisis detection with helpline responses
  - Intent classification (LLM + keyword fallback)
  - Output validation (email/CC/SSN filtering)
- **Memory Agent** (20 min)
  - Conversation context management
  - Message history storage
  - Cleanup routines
- **Query Expansion** (25 min)
  - Follow-up pattern detection (28 regex patterns)
  - Context extraction from conversation
  - Smart query rewriting
- **Streaming SSE** (20 min)
  - POST /query/stream endpoint
  - Async streaming implementation
  - OpenAI streaming adapter
- **Additional Testing & Documentation** (25 min)
  - Extended test coverage (guardrail, flow tests)
  - README documentation
  - Demo script with interactive mode

### Notes
- Leveraged existing knowledge of FastAPI, ChromaDB, and LangChain patterns
- Some components reused from previous projects with adaptations
- Testing and documentation done incrementally during development
- Total includes all core requirements + bonus features

---

## Contributing

1. Fork the repository
2. Create a new branch
3. Commit your changes
4. Push your branch
5. Open a Pull Request

---

## License

MIT License. See [LICENSE](LICENSE).

---

## Features

### Core
- FastAPI endpoint POST /query
- FastAPI endpoint POST /query/stream (SSE)
- Input validation (Pydantic)
- Async queue (asyncio.Queue)
- Product documents (JSON)
- Vector store (ChromaDB)
- Retriever agent
- Responder agent
- Guardrail agent (security, intent classification)
- Agent orchestration
- Callback webhook
- Pytest suite
- README
- .env config
- API key authentication (optional)

### Additional
- OpenAI/Claude integration
- Dockerfile
- docker-compose.yml
- Demo script

### Bonus
- Memory agent (conversation history)
- Guardrail (input/output validation)
- Structured logging (JSON)
- Retrieval metrics
- Streaming responses (SSE)
- Query expansion

---

### API Security

Authentication is optional. To enable:

1. Set `API_KEY` in your `.env` file
2. Send header `X-API-Key: <your_key>` in requests

**Protected endpoints:**
- POST /query (if API key is set)
- POST /query/stream (if API key is set)
- GET /stats (if API key is set)

**Public endpoints:**
- GET /health
- GET /

If API_KEY is not set, the API is open.
