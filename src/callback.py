import asyncio
from datetime import datetime
from typing import Any

import httpx

from src.config import get_settings
from src.logger import get_logger
from src.models import CallbackPayload, QueryStatus


class CallbackService:
    """
    Service to send HTTP callbacks with results.
    """
    def __init__(self) -> None:
        self.settings = get_settings()
        self.logger = get_logger("CallbackService")
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(
                timeout=self.settings.callback_timeout,
                connect=10.0
            ),
            headers={
                "Content-Type": "application/json",
                "User-Agent": "QA-Agentic-RAG/1.0"
            },
            limits=httpx.Limits(
                max_keepalive_connections=5,
                max_connections=10
            )
        )
        self.logger.info(
            "callback service initialized",
            timeout=self.settings.callback_timeout,
            retry_attempts=self.settings.callback_retry_attempts
        )

    async def close(self) -> None:
        await self.client.aclose()
        self.logger.info("callback service closed")

    async def send_callback(
        self,
        callback_url: str,
        payload: CallbackPayload
    ) -> bool:
        self.logger.info(
            "sending callback",
            url=callback_url,
            request_id=str(payload.request_id),
            status=payload.status.value
        )
        try:
            success = await self._send_with_retry(callback_url, payload)
            return success
        except Exception as e:
            self.logger.error(
                "callback failed after retries",
                url=callback_url,
                request_id=str(payload.request_id),
                error=str(e)
            )
            return False

    async def _send_with_retry(
        self,
        callback_url: str,
        payload: CallbackPayload
    ) -> bool:
        max_attempts = self.settings.callback_retry_attempts

        for attempt in range(1, max_attempts + 1):
            try:
                payload_dict = payload.model_dump(mode="json")
                response = await self.client.post(
                    callback_url,
                    json=payload_dict
                )
                response.raise_for_status()
                self.logger.info(
                    "callback sent successfully",
                    url=callback_url,
                    status_code=response.status_code,
                    attempt=attempt
                )
                return True

            except httpx.HTTPStatusError as e:
                self.logger.warning(
                    "callback HTTP error",
                    url=callback_url,
                    status_code=e.response.status_code,
                    attempt=attempt
                )

            except httpx.RequestError as e:
                self.logger.warning(
                    "callback connection error",
                    url=callback_url,
                    error=str(e),
                    attempt=attempt
                )

            if attempt < max_attempts:
                wait_time = 2 ** attempt
                self.logger.debug(
                    f"waiting {wait_time}s before next attempt"
                )
                await asyncio.sleep(wait_time)

        return False

    def build_payload(
        self,
        request_id: str,
        conversation_id: str | None,
        user_id: str,
        query: str,
        response: str,
        sources: list[str],
        confidence: float,
        status: QueryStatus,
        processing_time_ms: int
    ) -> CallbackPayload:
        from uuid import UUID
        return CallbackPayload(
            request_id=UUID(request_id) if isinstance(request_id, str) else request_id,
            conversation_id=conversation_id,
            user_id=user_id,
            query=query,
            response=response,
            sources=sources,
            confidence=confidence,
            status=status,
            processing_time_ms=processing_time_ms,
            timestamp=datetime.utcnow()
        )


_callback_service: CallbackService | None = None

def get_callback_service() -> CallbackService:
    global _callback_service
    if _callback_service is None:
        _callback_service = CallbackService()
    return _callback_service

