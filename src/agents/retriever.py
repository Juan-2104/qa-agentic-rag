from src.agents.base import BaseAgent
from src.models import AgentType, RetrievalResult
from src.vector_store import get_vector_store


class RetrieverAgent(BaseAgent[str, list[RetrievalResult]]):
    agent_type = AgentType.RETRIEVER

    def __init__(self) -> None:
        super().__init__()
        self._vector_store = None

    @property
    def vector_store(self):
        if self._vector_store is None:
            self._vector_store = get_vector_store()
        return self._vector_store

    async def process(self, query: str) -> list[RetrievalResult]:
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        self.logger.info(
            "retrieving relevant documents",
            query=query[:50] + "..." if len(query) > 50 else query
        )
        results = self.vector_store.search(query)
        if results:
            self.logger.info(
                "documents found",
                count=len(results),
                top_score=results[0].score,
                top_doc_id=results[0].document.id
            )
        else:
            self.logger.warning(
                "no relevant documents found",
                query=query
            )
        return results

    async def search_with_filters(
        self,
        query: str,
        category: str | None = None,
        min_price: float | None = None,
        max_price: float | None = None
    ) -> list[RetrievalResult]:
        results = await self.process(query)
        filtered_results: list[RetrievalResult] = []

        for result in results:
            metadata = result.document.metadata

            if category:
                doc_category = metadata.get("categoria", "").lower()
                if category.lower() not in doc_category:
                    continue

            if min_price is not None:
                doc_price = metadata.get("precio", 0)
                if doc_price < min_price:
                    continue

            if max_price is not None:
                doc_price = metadata.get("precio", float("inf"))
                if doc_price > max_price:
                    continue

            filtered_results.append(result)

        self.logger.info(
            "filtered results",
            original_count=len(results),
            filtered_count=len(filtered_results),
            filters={
                "category": category,
                "min_price": min_price,
                "max_price": max_price
            }
        )
        return filtered_results
