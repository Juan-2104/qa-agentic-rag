import pytest
from httpx import AsyncClient, ASGITransport


@pytest.mark.asyncio
class TestOrchestratorFlow:
    async def test_orchestrator_process_basic(self, orchestrator):
        input_data = {
            "query": "¿Qué smartphone me recomiendas?",
            "user_id": "test_user"
        }
        result = await orchestrator.process(input_data)
        assert "response" in result
        assert "sources" in result
        assert "confidence" in result
        assert "conversation_id" in result
        assert "processing_time_ms" in result
        assert result["processing_time_ms"] >= 0

    async def test_orchestrator_creates_conversation(self, orchestrator):
        input_data = {
            "query": "Busco auriculares",
            "user_id": "new_user"
        }
        result = await orchestrator.process(input_data)
        assert result["conversation_id"] is not None
        assert len(result["conversation_id"]) > 0

    async def test_orchestrator_uses_existing_conversation(self, orchestrator):
        first_input = {
            "query": "¿Tienen laptops?",
            "user_id": "conversation_user"
        }
        first_result = await orchestrator.process(first_input)
        conversation_id = first_result["conversation_id"]
        second_input = {
            "query": "¿Y cuánto cuestan?",
            "user_id": "conversation_user",
            "conversation_id": conversation_id
        }
        second_result = await orchestrator.process(second_input)
        assert second_result["conversation_id"] == conversation_id

    async def test_orchestrator_simple_method(self, orchestrator):
        response = await orchestrator.process_simple("¿Qué monitores tienen?")
        assert isinstance(response, str)
        assert len(response) > 0

    async def test_orchestrator_stats(self, orchestrator):
        stats = orchestrator.get_stats()
        assert "memory" in stats
        assert "retriever" in stats


@pytest.mark.asyncio
class TestMemoryAgentFlow:
    async def test_create_and_get_conversation(self, memory_agent):
        create_input = {
            "action": "create",
            "user_id": "mem_test_user"
        }
        create_response = await memory_agent.execute(create_input)
        assert create_response.success
        context = create_response.data
        assert context.conversation_id is not None
        get_input = {
            "action": "get",
            "conversation_id": context.conversation_id
        }
        get_response = await memory_agent.execute(get_input)
        assert get_response.success
        assert get_response.data.conversation_id == context.conversation_id

    async def test_add_messages_to_conversation(self, memory_agent):
        context = (await memory_agent.execute({
            "action": "create",
            "user_id": "msg_test_user"
        })).data
        await memory_agent.execute({
            "action": "add",
            "conversation_id": context.conversation_id,
            "user_id": "msg_test_user",
            "message": {"role": "user", "content": "Hola"}
        })
        await memory_agent.execute({
            "action": "add",
            "conversation_id": context.conversation_id,
            "user_id": "msg_test_user",
            "message": {"role": "assistant", "content": "¡Hola! ¿En qué puedo ayudarte?"}
        })
        updated = (await memory_agent.execute({
            "action": "get",
            "conversation_id": context.conversation_id
        })).data
        assert len(updated.messages) == 2
        assert updated.messages[0].role == "user"
        assert updated.messages[1].role == "assistant"

    async def test_conversation_cleanup(self, memory_agent):
        context = (await memory_agent.execute({
            "action": "create",
            "user_id": "cleanup_user"
        })).data
        await memory_agent.execute({
            "action": "clear",
            "conversation_id": context.conversation_id
        })
        result = await memory_agent.execute({
            "action": "get",
            "conversation_id": context.conversation_id
        })
        assert result.data is None

    async def test_memory_stats(self, memory_agent):
        stats = memory_agent.get_stats()
        assert "active_conversations" in stats
        assert "total_messages" in stats
        assert "max_messages_per_conversation" in stats


@pytest.mark.asyncio
class TestAPIFlow:
    async def test_root_endpoint(self):
        from src.api import app
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["service"] == "QA Agentic RAG"

    async def test_health_endpoint(self):
        from src.api import app
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "version" in data

    async def test_query_endpoint_validation(self):
        from src.api import app
        from src.config import get_settings
        invalid_data = {
            "user_id": "",
            "query": "test"
        }
        headers = {}
        settings = get_settings()
        if settings.api_key:
            headers["X-API-Key"] = settings.api_key
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post("/query", json=invalid_data, headers=headers)
        assert response.status_code == 422

    async def test_stats_endpoint(self):
        from src.api import app
        from src.config import get_settings
        headers = {}
        settings = get_settings()
        if settings.api_key:
            headers["X-API-Key"] = settings.api_key
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/stats", headers=headers)
        assert response.status_code == 200
        data = response.json()
        assert "version" in data


class TestModelsIntegration:
    def test_callback_payload_serialization(self):
        from uuid import uuid4
        from datetime import datetime
        from src.models import CallbackPayload, QueryStatus

        payload = CallbackPayload(
            request_id=uuid4(),
            user_id="test_user",
            query="Test query",
            response="Test response",
            sources=["DOC-1", "DOC-2"],
            confidence=0.85,
            status=QueryStatus.COMPLETED,
            processing_time_ms=150,
            timestamp=datetime.utcnow()
        )
        json_data = payload.model_dump(mode="json")
        assert isinstance(json_data["request_id"], str)
        assert json_data["confidence"] == 0.85
        assert json_data["status"] == "completed"
        assert isinstance(json_data["timestamp"], str)
