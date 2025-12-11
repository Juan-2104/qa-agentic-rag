import re
import time
from typing import Any

from src.agents.base import BaseAgent
from src.agents.retriever import RetrieverAgent
from src.agents.responder import ResponderAgent
from src.agents.memory import MemoryAgent
from src.agents.guardrail import GuardrailAgent
from src.config import get_settings
from src.models import AgentType, ConversationMessage

# Patterns for detecting follow-up queries, not tied to any specific products
FOLLOWUP_PATTERNS = [
    r"^(cuánto|cuanto|qué precio|que precio|precio)",
    r"(cuesta|cuestan|vale|valen)\??$",
    r"^(tiene|tienen|trae|traen|incluye)\b",
    r"^(es|son|está|están)\b.{0,20}\??$",
    r"\b(ese|esa|esos|esas|este|esta|estos|estas)\b",
    r"\b(lo|la|los|las)\s+(quiero|llevo|compro)",
    r"^(me lo llevo|lo quiero|me interesa|va|dale|ok|listo)",
    r"^(sí|si|no|claro|obvio|seguro)\b",
    r"^y\s+(la|el|tiene|viene|es|son|cuánto|que|qué)",
    r"^(pero|aunque|además|también)\b",
    r"^(batería|bateria|duración|duracion|garantía|garantia|envío|envio|color|colores)\b",
    r"(suena|suenan|funciona|funcionan|sirve|sirven)\b.*\??$",
    r"^(mejor|peor|más|menos|otro|otra|diferente)",
]

class Orchestrator(BaseAgent[dict[str, Any], dict[str, Any]]):
    agent_type = AgentType.ORCHESTRATOR

    def __init__(self) -> None:
        super().__init__()
        self.settings = get_settings()
        self.guardrail = GuardrailAgent()
        self.retriever = RetrieverAgent()
        self.responder = ResponderAgent()
        self.memory = MemoryAgent()
        self.logger.info(
            "orchestrator initialized",
            agents=["guardrail", "retriever", "responder", "memory"]
        )

    async def _get_or_create_conversation(
        self,
        conversation_id: str | None,
        user_id: str
    ) -> tuple[Any, list, str]:
        conversation_context = None
        conversation_history = []

        if conversation_id:
            memory_response = await self.memory.execute({
                "action": "get",
                "conversation_id": conversation_id
            })

            if memory_response.success and memory_response.data:
                conversation_context = memory_response.data
                conversation_history = conversation_context.messages
                self.logger.debug(
                    "conversation context loaded",
                    conversation_id=conversation_id,
                    messages=len(conversation_history)
                )
            else:
                self.logger.debug(
                    "conversation_id not found, creating with client ID",
                    conversation_id=conversation_id
                )

                await self.memory.execute({
                    "action": "add",
                    "conversation_id": conversation_id,
                    "user_id": user_id,
                    "message": {"role": "system", "content": "Conversation started"}
                })

                memory_response = await self.memory.execute({
                    "action": "get",
                    "conversation_id": conversation_id
                })

                if memory_response.success and memory_response.data:
                    conversation_context = memory_response.data
                    conversation_context.messages = []
                    conversation_history = []

        if not conversation_context:
            memory_response = await self.memory.execute({
                "action": "create",
                "user_id": user_id
            })

            if memory_response.success:
                conversation_context = memory_response.data
                conversation_id = conversation_context.conversation_id
                self.logger.debug(
                    "new conversation created",
                    conversation_id=conversation_id
                )

        return conversation_context, conversation_history, conversation_id

    def _is_followup_query(self, query: str) -> bool:
        query_lower = query.lower().strip()
        words = query_lower.split()

        if len(words) <= 3:
            for pattern in FOLLOWUP_PATTERNS:
                if re.search(pattern, query_lower, re.IGNORECASE):
                    return True

        if len(words) <= 5:
            is_question = "?" in query or query_lower.startswith(
                ("tiene", "es", "son", "cuanto", "cuánto", "puede", "viene", "trae", "hay")
            )
            if is_question:
                for pattern in FOLLOWUP_PATTERNS:
                    if re.search(pattern, query_lower, re.IGNORECASE):
                        return True

        return False

    def _extract_context_from_history(
        self,
        history: list[ConversationMessage],
        max_chars: int = 500
    ) -> str:
        if not history:
            return ""

        context_parts = []
        chars_used = 0

        for msg in reversed(history):
            if msg.role != "assistant":
                continue

            content = msg.content
            clean_content = re.sub(r'[^\w\s$.,!?¿¡áéíóúñü-]', '', content, flags=re.IGNORECASE)
            lines = clean_content.split('\n')
            relevant_text = ' '.join(lines[:3])[:300]

            if relevant_text and chars_used + len(relevant_text) <= max_chars:
                context_parts.append(relevant_text)
                chars_used += len(relevant_text)

            if len(context_parts) >= 2:
                break

        return " | ".join(context_parts)

    def _expand_query_with_context(
        self,
        query: str,
        history: list[ConversationMessage]
    ) -> str:
        if not history:
            return query

        if not self._is_followup_query(query):
            self.logger.debug(
                "query does not need expansion",
                query=query[:50]
            )
            return query

        context = self._extract_context_from_history(history)

        if not context:
            self.logger.debug(
                "no context found in history",
                query=query[:50]
            )
            return query

        expanded = f"{query} [contexto: {context}]"
        self.logger.info(
            "query expanded with semantic context",
            original=query,
            context_length=len(context),
            expanded_length=len(expanded)
        )
        return expanded

    async def process(self, input_data: dict[str, Any]) -> dict[str, Any]:
        start_time = time.perf_counter()

        query = input_data.get("query", "")
        user_id = input_data.get("user_id", "unknown")
        conversation_id = input_data.get("conversation_id")

        guardrail_response = await self.guardrail.execute(query)
        if not guardrail_response.success or not guardrail_response.data:
            error_msg = guardrail_response.error or "Query not valid"
            self.logger.warning("query_rejected_by_guardrail", error=error_msg)
            raise ValueError(error_msg)

        query = guardrail_response.data

        self.logger.info(
            "query_validated",
            query_length=len(query),
            user_id=user_id,
            has_conversation=bool(conversation_id)
        )

        conversation_context, conversation_history, conversation_id = \
            await self._get_or_create_conversation(conversation_id, user_id)

        original_query = query
        retrieval_query = self._expand_query_with_context(query, conversation_history)

        retriever_response = await self.retriever.execute(retrieval_query)

        documents = []
        sources = []
        confidence = 0.0

        if retriever_response.success and retriever_response.data:
            documents = retriever_response.data
            sources = [doc.document.id for doc in documents]
            if documents:
                confidence = sum(doc.score for doc in documents) / len(documents)

            self.logger.debug(
                "documents retrieved",
                count=len(documents),
                avg_confidence=f"{confidence:.2%}",
                query_expanded=retrieval_query != original_query
            )
        else:
            self.logger.warning(
                "retriever did not find documents",
                error=retriever_response.error
            )

        responder_input = {
            "query": original_query,
            "documents": documents,
            "conversation_history": conversation_history
        }

        responder_response = await self.responder.execute(responder_input)
        response_text = ""

        if responder_response.success and responder_response.data:
            response_text = responder_response.data

            self.logger.debug(
                "response generated",
                length=len(response_text)
            )

            try:
                validated_response = self.guardrail.validate_output(response_text, query)
                response_text = validated_response
                self.logger.debug("response_validated")
            except Exception as e:
                self.logger.error("guardrail_rejected_response", error=str(e))
                response_text = (
                    "Lo siento, no puedo proporcionar esa información. "
                    "¿Puedo ayudarte con algo más sobre nuestros productos?"
                )
        else:
            response_text = (
                "Lo siento, no pude procesar tu consulta en este momento. "
                "¿Podrías intentarlo de nuevo?"
            )
            self.logger.error("responder failed", error=responder_response.error)

        await self.memory.execute({
            "action": "add",
            "conversation_id": conversation_id,
            "user_id": user_id,
            "message": {"role": "user", "content": original_query}
        })

        await self.memory.execute({
            "action": "add",
            "conversation_id": conversation_id,
            "user_id": user_id,
            "message": {"role": "assistant", "content": response_text}
        })

        elapsed_ms = int((time.perf_counter() - start_time) * 1000)

        result = {
            "response": response_text,
            "sources": sources,
            "confidence": round(confidence, 4),
            "conversation_id": conversation_id,
            "processing_time_ms": elapsed_ms,
            "agents_executed": ["guardrail", "memory", "retriever", "responder"]
        }

        self.logger.info(
            "pipeline completed",
            elapsed_ms=elapsed_ms,
            sources_count=len(sources),
            confidence=f"{confidence:.2%}",
            conversation_id=conversation_id,
            query_was_expanded=retrieval_query != original_query
        )

        return result

    async def process_simple(self, query: str, user_id: str = "default") -> str:
        result = await self.process({"query": query, "user_id": user_id})
        return result.get("response", "")

    def get_stats(self) -> dict[str, Any]:
        return {
            "memory": self.memory.get_stats(),
            "retriever": {
                "vector_store": self.retriever.vector_store.get_collection_stats()
            }
        }

    async def stream(self, input_data: dict[str, Any]):
        start_time = time.perf_counter()
        query = input_data.get("query", "")
        user_id = input_data.get("user_id", "unknown")
        conversation_id = input_data.get("conversation_id")

        guardrail_response = await self.guardrail.execute(query)
        if not guardrail_response.success or not guardrail_response.data:
            error_msg = guardrail_response.error or "Query not valid"
            async def _error_gen():
                yield f"Error: {error_msg}"
            return _error_gen(), {"error": error_msg, "conversation_id": None}

        query = guardrail_response.data

        conversation_context, conversation_history, conversation_id = \
            await self._get_or_create_conversation(conversation_id, user_id)

        original_query = query
        retrieval_query = self._expand_query_with_context(query, conversation_history)

        retriever_response = await self.retriever.execute(retrieval_query)
        documents = retriever_response.data if retriever_response.success else []
        sources = [doc.document.id for doc in documents] if documents else []
        confidence = (
            sum(doc.score for doc in documents) / len(documents)
            if documents else 0.0
        )

        responder_input = {
            "query": original_query,
            "documents": documents,
            "conversation_history": conversation_history
        }

        async def _generator():
            response_text = ""
            try:
                async for chunk in self.responder.stream(responder_input):
                    response_text += chunk
                    yield chunk
            finally:
                await self.memory.execute({
                    "action": "add",
                    "conversation_id": conversation_id,
                    "user_id": user_id,
                    "message": {"role": "user", "content": original_query}
                })
                await self.memory.execute({
                    "action": "add",
                    "conversation_id": conversation_id,
                    "user_id": user_id,
                    "message": {"role": "assistant", "content": response_text}
                })
                elapsed_ms = int((time.perf_counter() - start_time) * 1000)
                self.logger.info(
                    "stream completed",
                    elapsed_ms=elapsed_ms,
                    sources_count=len(sources),
                    confidence=f"{confidence:.2%}",
                    conversation_id=conversation_id
                )

        return _generator(), {
            "conversation_id": conversation_id,
            "sources": sources,
            "confidence": round(confidence, 4)
        }