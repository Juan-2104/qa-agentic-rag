import asyncio
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, status, Depends, Header
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

from src import __version__
from src.agents.orchestrator import Orchestrator
from src.callback import get_callback_service, CallbackService
from src.config import get_settings
from src.logger import setup_logging
from src.models import (
    QueryRequest,
    QueryResponse,
    HealthResponse,
    QueryStatus,
)
from src.queue import AsyncQueue, QueueItem

orchestrator: Orchestrator | None = None
queue: AsyncQueue | None = None
callback_service: CallbackService | None = None
logger = None

async def verify_api_key(x_api_key: str | None = Header(default=None)) -> None:
    settings = get_settings()
    if settings.api_key:
        if not x_api_key or x_api_key != settings.api_key:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid API key"
            )

async def process_queue_item(item: QueueItem) -> dict[str, Any]:
    global orchestrator, callback_service, logger
    try:
        result = await orchestrator.process({
            "query": item.query,
            "user_id": item.user_id,
            "conversation_id": item.conversation_id
        })
        payload = callback_service.build_payload(
            request_id=str(item.request_id),
            conversation_id=result.get("conversation_id"),
            user_id=item.user_id,
            query=item.query,
            response=result.get("response", ""),
            sources=result.get("sources", []),
            confidence=result.get("confidence", 0.0),
            status=QueryStatus.COMPLETED,
            processing_time_ms=result.get("processing_time_ms", 0)
        )
        if item.callback_url:
            await callback_service.send_callback(item.callback_url, payload)
        return result
    except Exception as e:
        logger.error(
            "error processing query",
            request_id=str(item.request_id),
            error=str(e)
        )
        if item.callback_url and callback_service:
            error_payload = callback_service.build_payload(
                request_id=str(item.request_id),
                conversation_id=result.get("conversation_id") if 'result' in locals() else None,
                user_id=item.user_id,
                query=item.query,
                response=f"Error processing query: {str(e)}",
                sources=[],
                confidence=0.0,
                status=QueryStatus.FAILED,
                processing_time_ms=0
            )
            await callback_service.send_callback(item.callback_url, error_payload)
        raise

@asynccontextmanager
async def lifespan(app: FastAPI):
    global orchestrator, queue, callback_service, logger

    logger = setup_logging()
    logger.info("starting application", version=__version__)

    orchestrator = Orchestrator()
    callback_service = get_callback_service()
    queue = AsyncQueue(processing_callback=process_queue_item)
    await queue.start_workers()

    cleanup_task = asyncio.create_task(_periodic_cleanup())

    logger.info("application started")

    yield

    logger.info("shutting down application")

    cleanup_task.cancel()
    try:
        await cleanup_task
    except asyncio.CancelledError:
        pass

    if queue:
        await queue.stop_workers()
    if callback_service:
        await callback_service.close()

    logger.info("application shut down")

async def _periodic_cleanup():
    global orchestrator, logger
    while True:
        try:
            await asyncio.sleep(3600)
            if orchestrator and orchestrator.memory:
                cleaned = orchestrator.memory.cleanup_old_conversations()
                if cleaned > 0:
                    logger.info(
                        "old conversations cleaned",
                        count=cleaned
                    )
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.error("error in periodic cleanup", error=str(e))

app = FastAPI(
    title="QA Agentic RAG",
    description="Multi-agent RAG Q&A system for product questions.",
    version=__version__,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post(
    "/query",
    response_model=QueryResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Submit a question",
    description="Receives a question and queues it for processing. The response will be sent to the callback URL.",
    tags=["Queries"]
)
async def create_query(
    request: QueryRequest,
    _: None = Depends(verify_api_key)
) -> QueryResponse:
    global queue, logger
    logger.info(
        "query received",
        user_id=request.user_id,
        query=request.query[:50] + "..." if len(request.query) > 50 else request.query
    )
    try:
        item = await queue.enqueue(
            user_id=request.user_id,
            query=request.query,
            conversation_id=request.conversation_id,
            callback_url=request.callback_url
        )
        return QueryResponse(
            request_id=item.request_id,
            status=QueryStatus.PENDING,
            message="Query received and queued for processing",
            estimated_time_seconds=5
        )
    except Exception as e:
        logger.error("error enqueueing query", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The system is overloaded. Please try again later."
        )

@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health Check",
    description="Check the status of the service and its components.",
    tags=["System"]
)
async def health_check() -> HealthResponse:
    global orchestrator, queue
    components = {
        "orchestrator": "healthy" if orchestrator else "not_initialized",
        "queue": "healthy" if queue and queue._running else "not_running",
        "callback_service": "healthy" if callback_service else "not_initialized"
    }
    all_healthy = all(v == "healthy" for v in components.values())
    return HealthResponse(
        status="healthy" if all_healthy else "degraded",
        version=__version__,
        components=components
    )

@app.get(
    "/stats",
    summary="System statistics",
    description="Get metrics and stats of the components.",
    tags=["System"]
)
async def get_stats(
    _: None = Depends(verify_api_key)
) -> dict[str, Any]:
    global orchestrator, queue
    stats = {
        "version": __version__,
        "queue": queue.get_stats() if queue else {},
        "orchestrator": orchestrator.get_stats() if orchestrator else {}
    }
    return stats

@app.get(
    "/",
    summary="Root",
    description="Basic API information.",
    tags=["System"]
)
async def root() -> dict[str, str]:
    return {
        "service": "QA Agentic RAG",
        "version": __version__,
        "docs": "/docs",
        "health": "/health"
    }

@app.post(
    "/query/stream",
    summary="Stream question (SSE)",
    description="Processes question and streams tokens using Server-Sent Events. Does not use the queue.",
    tags=["Queries"]
)
async def stream_query(
    request: QueryRequest,
    _: None = Depends(verify_api_key)
):
    global orchestrator

    async def event_generator():
        try:
            stream_gen, meta = await orchestrator.stream({
                "query": request.query,
                "user_id": request.user_id,
                "conversation_id": request.conversation_id
            })
            async for chunk in stream_gen:
                yield f"data: {chunk}\n\n"
            yield f"data: [DONE] sources={meta.get('sources', [])} confidence={meta.get('confidence', 0)}\n\n"
        except Exception as e:
            yield f"data: ERROR: {str(e)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
