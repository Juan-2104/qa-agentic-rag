import asyncio
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Awaitable
from uuid import UUID, uuid4

from src.config import get_settings
from src.logger import get_logger
from src.models import QueryStatus


@dataclass
class QueueItem:
    request_id: UUID
    user_id: str
    query: str
    conversation_id: str | None = None
    callback_url: str | None = None
    status: QueryStatus = QueryStatus.PENDING
    created_at: datetime = field(default_factory=datetime.utcnow)
    metadata: dict[str, Any] = field(default_factory=dict)


class AsyncQueue:
    def __init__(
        self,
        processing_callback: Callable[[QueueItem], Awaitable[dict[str, Any]]]
    ) -> None:
        self.settings = get_settings()
        self.logger = get_logger("AsyncQueue")
        self.queue: asyncio.Queue[QueueItem] = asyncio.Queue(
            maxsize=self.settings.max_queue_size
        )
        self.processing_callback = processing_callback
        self._workers: list[asyncio.Task] = []
        self._running = False
        self._processed_count = 0
        self._failed_count = 0
        self._total_processing_time_ms = 0

        self.logger.info(
            "async queue initialized",
            max_size=self.settings.max_queue_size,
            worker_count=self.settings.worker_count
        )

    async def start_workers(self) -> None:
        self._running = True

        for i in range(self.settings.worker_count):
            worker = asyncio.create_task(
                self._worker_loop(worker_id=i),
                name=f"queue_worker_{i}"
            )
            self._workers.append(worker)

        self.logger.info(
            "workers started",
            count=self.settings.worker_count
        )

    async def stop_workers(self) -> None:
        self._running = False

        try:
            await asyncio.wait_for(
                self.queue.join(),
                timeout=30.0
            )
        except asyncio.TimeoutError:
            self.logger.warning("timed out waiting for queue to drain")

        for worker in self._workers:
            worker.cancel()

        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()

        self.logger.info("workers stopped")

    async def _worker_loop(self, worker_id: int) -> None:
        self.logger.debug(f"worker {worker_id} started")

        while self._running:
            try:
                try:
                    item = await asyncio.wait_for(
                        self.queue.get(),
                        timeout=1.0
                    )
                except asyncio.TimeoutError:
                    continue

                await self._process_item(item, worker_id)
                self.queue.task_done()

            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(
                    "error in worker loop",
                    worker_id=worker_id,
                    error=str(e)
                )

        self.logger.debug(f"worker {worker_id} stopped")

    async def _process_item(self, item: QueueItem, worker_id: int) -> None:
        start_time = time.perf_counter()

        self.logger.info(
            "processing item",
            request_id=str(item.request_id),
            worker_id=worker_id,
            query=item.query[:30] + "..."
        )

        item.status = QueryStatus.PROCESSING

        try:
            result = await self.processing_callback(item)

            item.status = QueryStatus.COMPLETED

            elapsed_ms = int((time.perf_counter() - start_time) * 1000)
            self._processed_count += 1
            self._total_processing_time_ms += elapsed_ms

            self.logger.info(
                "item processed",
                request_id=str(item.request_id),
                elapsed_ms=elapsed_ms,
                status="completed"
            )

        except Exception as e:
            item.status = QueryStatus.FAILED
            self._failed_count += 1

            self.logger.error(
                "error processing item",
                request_id=str(item.request_id),
                error=str(e)
            )

    async def enqueue(
        self,
        user_id: str,
        query: str,
        conversation_id: str | None = None,
        callback_url: str | None = None,
        metadata: dict[str, Any] | None = None
    ) -> QueueItem:
        item = QueueItem(
            request_id=uuid4(),
            user_id=user_id,
            query=query,
            conversation_id=conversation_id,
            callback_url=callback_url or self.settings.callback_url,
            metadata=metadata or {}
        )

        await self.queue.put(item)

        self.logger.info(
            "item enqueued",
            request_id=str(item.request_id),
            queue_size=self.queue.qsize()
        )

        return item

    def get_stats(self) -> dict[str, Any]:
        avg_processing_time = (
            self._total_processing_time_ms / self._processed_count
            if self._processed_count > 0 else 0
        )

        return {
            "queue_size": self.queue.qsize(),
            "max_size": self.settings.max_queue_size,
            "worker_count": len(self._workers),
            "running": self._running,
            "processed_count": self._processed_count,
            "failed_count": self._failed_count,
            "avg_processing_time_ms": round(avg_processing_time, 2)
        }

