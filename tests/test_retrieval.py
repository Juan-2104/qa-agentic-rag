import pytest

class TestVectorStore:
    def test_vector_store_initialization(self):
        from src.vector_store import VectorStore
        vs = VectorStore()
        assert vs.embedding_model is not None
        assert vs.chroma_client is not None
        assert vs.collection is not None

    def test_load_documents(self):
        from src.vector_store import get_vector_store
        vs = get_vector_store()
        stats = vs.get_collection_stats()
        assert stats["document_count"] >= 0

    def test_search_returns_results(self):
        from src.vector_store import get_vector_store
        vs = get_vector_store()
        vs.load_documents_from_directory()
        results = vs.search("smartphone con buena cámara")
        assert isinstance(results, list)
        if vs.get_collection_stats()["document_count"] > 0:
            assert len(results) > 0

    def test_search_scores_are_valid(self):
        from src.vector_store import get_vector_store
        vs = get_vector_store()
        vs.load_documents_from_directory()
        results = vs.search("laptop para programar")
        for result in results:
            assert 0.0 <= result.score <= 1.0
            assert result.rank >= 1

    def test_search_results_have_required_fields(self):
        from src.vector_store import get_vector_store
        vs = get_vector_store()
        vs.load_documents_from_directory()
        results = vs.search("auriculares bluetooth")
        for result in results:
            assert result.document is not None
            assert result.document.id is not None
            assert result.document.content is not None
            assert result.score is not None
            assert result.rank is not None

    def test_search_results_ordered_by_relevance(self):
        from src.vector_store import get_vector_store
        vs = get_vector_store()
        vs.load_documents_from_directory()
        results = vs.search("monitor gaming")
        if len(results) >= 2:
            for i in range(len(results) - 1):
                assert results[i].score >= results[i + 1].score

    def test_search_respects_top_k(self):
        from src.vector_store import get_vector_store
        vs = get_vector_store()
        vs.load_documents_from_directory()
        results_2 = vs.search("teclado", top_k=2)
        results_5 = vs.search("teclado", top_k=5)
        assert len(results_2) <= 2
        assert len(results_5) <= 5

@pytest.mark.asyncio
class TestRetrieverAgent:
    async def test_retriever_process(self, retriever_agent):
        results = await retriever_agent.process("cámara profesional")
        assert isinstance(results, list)

    async def test_retriever_execute(self, retriever_agent):
        from src.models import AgentType
        response = await retriever_agent.execute("tablet para dibujo")
        assert response.agent_type == AgentType.RETRIEVER
        assert response.processing_time_ms >= 0

    async def test_retriever_empty_query_fails(self, retriever_agent):
        response = await retriever_agent.execute("")
        assert response.success is False
        assert response.error is not None

    async def test_retriever_with_filters(self, retriever_agent):
        results = await retriever_agent.search_with_filters(
            query="dispositivo electrónico",
            category="electrónica"
        )
        assert isinstance(results, list)
