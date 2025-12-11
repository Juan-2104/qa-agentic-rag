import asyncio
import os
import tempfile
from typing import Generator

import pytest
import pytest_asyncio

# Setup for tests
os.environ["OPENAI_API_KEY"] = ""
os.environ["ANTHROPIC_API_KEY"] = ""
os.environ["DEBUG_MODE"] = "true"
os.environ["LOG_LEVEL"] = "WARNING"
os.environ["LOG_FORMAT"] = "console"


@pytest.fixture(scope="session")
def event_loop() -> Generator[asyncio.AbstractEventLoop, None, None]:
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    yield loop
    loop.close()


@pytest.fixture(scope="session")
def temp_data_dir() -> Generator[str, None, None]:
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture
def sample_query() -> str:
    return "¿Cuál es el mejor smartphone para fotografía?"


@pytest.fixture
def sample_user_id() -> str:
    return "test_user_123"


@pytest.fixture
def sample_product_data() -> dict:
    return {
        "id": "TEST-001",
        "nombre": "Test Smartphone Pro",
        "categoria": "Electrónica",
        "precio": 599.99,
        "moneda": "USD",
        "descripcion": "Smartphone de prueba con cámara de 50MP y pantalla OLED",
        "especificaciones": {
            "pantalla": "6.5 pulgadas OLED",
            "camara": "50MP",
            "bateria": "4500mAh"
        },
        "stock": 100,
        "calificacion": 4.5,
        "tags": ["smartphone", "cámara", "test"]
    }


@pytest.fixture
def invalid_queries() -> list[str]:
    return [
        "",
        "   ",
        "ab",
    ]


@pytest.fixture
def valid_queries() -> list[str]:
    return [
        "¿Tienen laptops?",
        "Busco auriculares con cancelación de ruido",
        "¿Cuál es el precio del smartphone Galaxy Pro?",
        "Necesito una tablet para dibujo profesional"
    ]


@pytest_asyncio.fixture
async def orchestrator():
    from src.agents.orchestrator import Orchestrator
    orch = Orchestrator()
    yield orch


@pytest_asyncio.fixture
async def retriever_agent():
    from src.agents.retriever import RetrieverAgent
    agent = RetrieverAgent()
    yield agent


@pytest_asyncio.fixture
async def memory_agent():
    from src.agents.memory import MemoryAgent
    agent = MemoryAgent()
    yield agent

