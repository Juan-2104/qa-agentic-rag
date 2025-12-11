import logging
import sys
from typing import Any

import structlog
from structlog.types import Processor

from src.config import get_settings


def setup_logging() -> structlog.BoundLogger:
    """
    Setup structured logging using structlog.
    Returns a BoundLogger ready for use.
    """
    settings = get_settings()

    shared_processors: list[Processor] = [
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
    ]

    if settings.log_format == "json":
        final_processor: Processor = structlog.processors.JSONRenderer()
    else:
        final_processor = structlog.dev.ConsoleRenderer(
            colors=True,
            exception_formatter=structlog.dev.plain_traceback,
        )

    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    handler = logging.StreamHandler(sys.stdout)
    formatter = structlog.stdlib.ProcessorFormatter(
        processor=final_processor,
        foreign_pre_chain=shared_processors,
    )
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(settings.log_level)

    return structlog.get_logger("qa_agentic_rag")


def get_logger(name: str | None = None) -> structlog.BoundLogger:
    """
    Get a named logger. Useful for filtering logs by module/component.
    """
    if name:
        return structlog.get_logger(name)
    return structlog.get_logger("qa_agentic_rag")


class LoggerMixin:
    """
    Mixin to add structured logging to any class. The logger is named after the class.
    """
    @property
    def logger(self) -> structlog.BoundLogger:
        return get_logger(self.__class__.__name__)

