import time
from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar

from src.logger import LoggerMixin
from src.models import AgentResponse, AgentType

InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")


class BaseAgent(ABC, LoggerMixin, Generic[InputT, OutputT]):
    """
    Base class for all agents. Provides common interface and shared logic.
    """

    agent_type: AgentType

    def __init__(self, name: str | None = None) -> None:
        self.name = name or self.__class__.__name__
        self.logger.info(
            "agent initialized",
            agent_type=self.agent_type.value,
            name=self.name
        )

    @abstractmethod
    async def process(self, input_data: InputT) -> OutputT:
        """Process input and produce output. Must be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement process()")

    async def execute(self, input_data: InputT) -> AgentResponse:
        """
        Runs the agent, includes error handling and timing.
        """
        start_time = time.perf_counter()
        self.logger.info(
            "agent execution started",
            agent_type=self.agent_type.value,
            input_preview=str(input_data)[:100]
        )

        try:
            result = await self.process(input_data)
            elapsed_ms = int((time.perf_counter() - start_time) * 1000)
            self.logger.info(
                "agent execution completed",
                agent_type=self.agent_type.value,
                elapsed_ms=elapsed_ms,
                success=True
            )
            return AgentResponse(
                agent_type=self.agent_type,
                success=True,
                data=result,
                error=None,
                processing_time_ms=elapsed_ms
            )
        except Exception as e:
            elapsed_ms = int((time.perf_counter() - start_time) * 1000)
            self.logger.error(
                "agent execution failed",
                agent_type=self.agent_type.value,
                error=str(e),
                elapsed_ms=elapsed_ms
            )
            return AgentResponse(
                agent_type=self.agent_type,
                success=False,
                data=None,
                error=str(e),
                processing_time_ms=elapsed_ms
            )

    def __repr__(self) -> str:
        return f"<{self.name}({self.agent_type.value})>"

