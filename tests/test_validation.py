import pytest
from pydantic import ValidationError

from src.models import QueryRequest, QueryResponse, QueryStatus


class TestQueryRequestValidation:
    # QueryRequest input validation tests

    def test_valid_request_basic(self):
        data = {
            "user_id": "user_123",
            "query": "¿Tienen smartphones disponibles?"
        }
        request = QueryRequest(**data)
        assert request.user_id == "user_123"
        assert request.query == "¿Tienen smartphones disponibles?"
        assert request.conversation_id is None
        assert request.callback_url is None

    def test_valid_request_with_all_fields(self):
        data = {
            "user_id": "user_456",
            "query": "Busco auriculares",
            "conversation_id": "conv_789",
            "callback_url": "https://webhook.site/test"
        }
        request = QueryRequest(**data)
        assert request.user_id == "user_456"
        assert request.query == "Busco auriculares"
        assert request.conversation_id == "conv_789"
        assert request.callback_url == "https://webhook.site/test"

    def test_invalid_empty_user_id(self):
        data = {
            "user_id": "",
            "query": "¿Tienen laptops?"
        }
        with pytest.raises(ValidationError) as exc_info:
            QueryRequest(**data)
        errors = exc_info.value.errors()
        assert any("user_id" in str(e) for e in errors)

    def test_invalid_empty_query(self):
        data = {
            "user_id": "user_123",
            "query": ""
        }
        with pytest.raises(ValidationError) as exc_info:
            QueryRequest(**data)
        errors = exc_info.value.errors()
        assert any("query" in str(e) for e in errors)

    def test_invalid_whitespace_query(self):
        data = {
            "user_id": "user_123",
            "query": "   "
        }
        with pytest.raises(ValidationError) as exc_info:
            QueryRequest(**data)
        errors = exc_info.value.errors()
        assert len(errors) > 0

    def test_invalid_short_query(self):
        data = {
            "user_id": "user_123",
            "query": "ab"
        }
        with pytest.raises(ValidationError):
            QueryRequest(**data)

    def test_query_trimmed(self):
        data = {
            "user_id": "user_123",
            "query": "  ¿Tienen tablets?  "
        }
        request = QueryRequest(**data)
        assert request.query == "¿Tienen tablets?"

    def test_missing_required_fields(self):
        with pytest.raises(ValidationError):
            QueryRequest(query="test query")
        with pytest.raises(ValidationError):
            QueryRequest(user_id="user_123")
        with pytest.raises(ValidationError):
            QueryRequest()


class TestQueryResponseModel:
    # QueryResponse output model validation

    def test_default_values(self):
        response = QueryResponse()
        assert response.request_id is not None
        assert response.status == QueryStatus.PENDING
        assert response.message == "Query recibida y en cola para procesamiento"
        assert response.estimated_time_seconds == 5

    def test_custom_values(self):
        from uuid import uuid4
        custom_id = uuid4()
        response = QueryResponse(
            request_id=custom_id,
            status=QueryStatus.PROCESSING,
            message="Custom message",
            estimated_time_seconds=10
        )
        assert response.request_id == custom_id
        assert response.status == QueryStatus.PROCESSING
        assert response.message == "Custom message"
        assert response.estimated_time_seconds == 10


class TestQueryStatus:
    def test_all_statuses_exist(self):
        assert QueryStatus.PENDING.value == "pending"
        assert QueryStatus.PROCESSING.value == "processing"
        assert QueryStatus.COMPLETED.value == "completed"
        assert QueryStatus.FAILED.value == "failed"
        assert QueryStatus.CALLBACK_SENT.value == "callback_sent"

    def test_status_is_string(self):
        status = QueryStatus.COMPLETED
        assert isinstance(status, str)
        assert status == "completed"

