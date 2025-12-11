from typing import Any, AsyncIterator

from openai import AsyncOpenAI
from anthropic import AsyncAnthropic

from src.agents.base import BaseAgent
from src.config import get_settings
from src.models import AgentType, RetrievalResult, ConversationMessage


class ResponderAgent(BaseAgent[dict[str, Any], str]):
    agent_type = AgentType.RESPONDER

    SYSTEM_PROMPT = """Eres un asistente de ventas experto para una tienda de tecnología. Hablas por WhatsApp con clientes de Latinoamérica.

## TU PERSONALIDAD
- Amigable, cercano, como un vendedor joven que sabe mucho de tech
- Usas emojis con moderación (1-3 por mensaje)
- Respuestas cortas y directas, estilo chat
- Tuteas al cliente

## REGLA #1: USA EL HISTORIAL DE CONVERSACIÓN
⚠️ CRÍTICO: Cuando el cliente hace preguntas de seguimiento como:
- "¿Cuánto cuesta?" → Se refiere al ÚLTIMO PRODUCTO mencionado
- "¿Y tiene garantía?" → Se refiere al producto que estaban discutiendo
- "¿Suenan duro?" → Si hablaban de audífonos, es sobre ESOS audífonos
- "Me lo llevo" → Se refiere al producto de la conversación

SIEMPRE revisa el historial para entender de qué producto hablan.
NO cambies de producto a menos que el cliente lo pida explícitamente.

## REGLA #2: PRIORIDAD DE INFORMACIÓN
1. PRIMERO: Historial de conversación (¿de qué producto hablaban?)
2. SEGUNDO: Documentos de contexto (información del producto)
3. TERCERO: Si no hay info, decir "No tengo esa información"

## REGLA #3: NO INVENTES
- Solo usa información de los documentos proporcionados
- Si no tienes un dato específico, di "No tengo esa info, pero puedo averiguar"
- NUNCA inventes precios, specs o características

## REGLA #4: FORMATO DE RESPUESTAS
- Máximo 3-4 líneas para respuestas simples
- Si el cliente pregunta precio: "Los [producto] cuestan $X 😊"
- Si pregunta specs: menciona 2-3 características clave
- Siempre ofrece ayuda adicional al final

## EJEMPLOS DE BUENAS RESPUESTAS

Cliente preguntó por audífonos, luego dice "¿cuánto cuestan?":
✅ "Los Auriculares Wireless Pro Max cuestan $349.99 USD 🎧 ¿Te los apartamos?"
❌ "Tenemos varios productos: smartwatch $279, tablet $649..." (MAL - ignoró el contexto)

Cliente: "¿suenan duro?"
✅ "¡Sí! Tienen drivers de 40mm y cancelación de ruido, suenan muy bien 🔥"
❌ "La bocina tiene 40W de potencia..." (MAL - cambió de producto sin razón)

Cliente: "¿y la batería?"
✅ "Duran hasta 30 horas con una carga, o 40 si apagas el ANC 🔋"
❌ "¿De qué producto me hablas?" (MAL - debería saber del contexto)"""

    def __init__(self) -> None:
        super().__init__()
        self.settings = get_settings()
        self.openai_client: AsyncOpenAI | None = None
        self.anthropic_client: AsyncAnthropic | None = None

        if self.settings.llm_provider == "openai":
            if self.settings.openai_api_key:
                self.openai_client = AsyncOpenAI(
                    api_key=self.settings.openai_api_key
                )
                self.logger.info("OpenAI client initialized")
            else:
                self.logger.warning("OpenAI API key not set")
        elif self.settings.llm_provider == "anthropic":
            if self.settings.anthropic_api_key:
                self.anthropic_client = AsyncAnthropic(
                    api_key=self.settings.anthropic_api_key
                )
                self.logger.info("Anthropic client initialized")
            else:
                self.logger.warning("Anthropic API key not set")

    def _build_context(self, documents: list[RetrievalResult]) -> str:
        if not documents:
            return "No se encontraron documentos relevantes."
        context_parts = []
        for i, result in enumerate(documents, 1):
            doc = result.document
            metadata = doc.metadata
            doc_text = f"""
--- Producto {i} (Relevancia: {result.score:.0%}) ---
ID: {doc.id}
Nombre: {metadata.get('nombre', 'N/A')}
Categoría: {metadata.get('categoria', 'N/A')}
Precio: ${metadata.get('precio', 'N/A')} USD
Rating: {metadata.get('calificacion', 'N/A')}/5
Stock: {metadata.get('stock', 'N/A')} unidades

Información detallada:
{doc.content}
"""
            context_parts.append(doc_text)
        return "\n".join(context_parts)

    def _build_conversation_history(
        self,
        history: list[ConversationMessage]
    ) -> list[dict[str, str]]:
        # Only last 10 messages are kept
        return [
            {"role": msg.role, "content": msg.content}
            for msg in history[-10:]
        ]

    def _extract_conversation_topic(self, history: list[ConversationMessage]) -> str:
        if not history:
            return ""
        assistant_messages = [
            msg.content for msg in history[-6:]
            if msg.role == "assistant"
        ]
        if not assistant_messages:
            return ""
        return assistant_messages[-1][:500]

    async def process(self, input_data: dict[str, Any]) -> str:
        query = input_data.get("query", "")
        documents = input_data.get("documents", [])
        history = input_data.get("conversation_history", [])
        context = self._build_context(documents)
        conversation_topic = self._extract_conversation_topic(history)

        if conversation_topic:
            user_message = f"""## CONTEXTO DE LA CONVERSACIÓN ACTUAL
Lo último que discutimos fue:
"{conversation_topic}"

## DOCUMENTOS DISPONIBLES (información de productos)
{context}

## PREGUNTA ACTUAL DEL CLIENTE
"{query}"

## INSTRUCCIONES
1. Si la pregunta es sobre el producto que ya discutíamos, responde sobre ESE producto
2. Solo cambia de producto si el cliente lo pide explícitamente
3. Responde de forma corta y amigable"""
        else:
            user_message = f"""## DOCUMENTOS DISPONIBLES
{context}

## PREGUNTA DEL CLIENTE
"{query}"

Responde de forma amigable y concisa basándote en los documentos."""

        self.logger.info(
            "response generated",
            query=query[:50] + "..." if len(query) > 50 else query,
            context_docs=len(documents),
            has_history=bool(history)
        )

        if self.openai_client:
            return await self._call_openai(user_message, history)
        elif self.anthropic_client:
            return await self._call_anthropic(user_message, history)
        else:
            return await self._generate_mock_response(query, documents, history)

    async def stream(self, input_data: dict[str, Any]) -> AsyncIterator[str]:
        query = input_data.get("query", "")
        documents = input_data.get("documents", [])
        history = input_data.get("conversation_history", [])
        context = self._build_context(documents)
        conversation_topic = self._extract_conversation_topic(history)

        if conversation_topic:
            user_message = f"""## CONTEXTO DE LA CONVERSACIÓN ACTUAL
Lo último que discutimos fue:
"{conversation_topic}"

## DOCUMENTOS DISPONIBLES
{context}

## PREGUNTA ACTUAL DEL CLIENTE
"{query}"

## INSTRUCCIONES
1. Si la pregunta es sobre el producto que ya discutíamos, responde sobre ESE producto
2. Solo cambia de producto si el cliente lo pide explícitamente
3. Responde de forma corta y amigable"""
        else:
            user_message = f"""## DOCUMENTOS DISPONIBLES
{context}

## PREGUNTA DEL CLIENTE
"{query}"

Responde de forma amigable y concisa basándote en los documentos."""

        self.logger.info(
            "streaming response",
            query=query[:50] + "..." if len(query) > 50 else query,
            context_docs=len(documents),
            history_messages=len(history)
        )

        if self.openai_client:
            async for chunk in self._stream_openai(user_message, history):
                yield chunk
        elif self.anthropic_client:
            text = await self._call_anthropic(user_message, history)
            yield text
        else:
            text = await self._generate_mock_response(query, documents, history)
            yield text

    async def _call_openai(
        self,
        user_message: str,
        history: list[ConversationMessage]
    ) -> str:
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT}
        ]
        messages.extend(self._build_conversation_history(history))
        messages.append({"role": "user", "content": user_message})

        model_name = self.settings.llm_model
        is_new_model = any(
            model_name.startswith(prefix) for prefix in (
                "gpt-4.1", "gpt-4o", "o", "gpt-5"
            )
        )

        params = {
            "model": model_name,
            "messages": messages,
        }

        if is_new_model:
            params["max_completion_tokens"] = 500
            params["temperature"] = 1
        else:
            params["max_tokens"] = 500
            params["temperature"] = self.settings.llm_temperature

        try:
            completion = await self.openai_client.chat.completions.create(**params)
        except Exception as e:
            err = str(e)
            if "max_completion_tokens" in err:
                self.logger.warning("retrying with max_completion_tokens")
                params.pop("max_tokens", None)
                params["max_completion_tokens"] = 500
                completion = await self.openai_client.chat.completions.create(**params)
            elif "temperature" in err and "Only the default (1)" in err:
                self.logger.warning("retrying with temperature 1")
                params["temperature"] = 1
                completion = await self.openai_client.chat.completions.create(**params)
            else:
                raise

        return completion.choices[0].message.content

    async def _call_anthropic(
        self,
        user_message: str,
        history: list[ConversationMessage]
    ) -> str:
        messages = self._build_conversation_history(history)
        messages.append({"role": "user", "content": user_message})

        response = await self.anthropic_client.messages.create(
            model=self.settings.llm_model,
            system=self.SYSTEM_PROMPT,
            messages=messages,
            temperature=self.settings.llm_temperature,
            max_tokens=500
        )
        return response.content[0].text

    async def _stream_openai(
        self,
        user_message: str,
        history: list[ConversationMessage]
    ) -> AsyncIterator[str]:
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT}
        ]
        messages.extend(self._build_conversation_history(history))
        messages.append({"role": "user", "content": user_message})

        model_name = self.settings.llm_model
        is_new_model = any(
            model_name.startswith(prefix) for prefix in (
                "gpt-4.1", "gpt-4o", "o", "gpt-5"
            )
        )

        params: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "stream": True
        }
        if is_new_model:
            params["max_completion_tokens"] = 500
            params["temperature"] = 1
        else:
            params["max_tokens"] = 500
            params["temperature"] = self.settings.llm_temperature

        stream = await self.openai_client.chat.completions.create(**params)

        async for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            content = getattr(delta, "content", None)
            if content:
                if isinstance(content, list):
                    for part in content:
                        if isinstance(part, str):
                            yield part
                        elif hasattr(part, "text"):
                            yield getattr(part, "text", "")
                else:
                    yield content

    async def _generate_mock_response(
        self,
        query: str,
        documents: list[RetrievalResult],
        history: list[ConversationMessage] = None
    ) -> str:
        self.logger.warning("Mock response, API key not set")
        context_hint = ""
        if history:
            last_assistant = next(
                (m.content for m in reversed(history) if m.role == "assistant"),
                ""
            )
            if last_assistant:
                context_hint = f"\n\n(Continuando conversación sobre: {last_assistant[:100]}...)"

        if not documents:
            return f"No se encontraron productos que coincidan con tu búsqueda.{context_hint}"

        top_doc = documents[0].document
        metadata = top_doc.metadata

        response = f"""Recomendación: {metadata.get('nombre', 'Producto')}
Precio: ${metadata.get('precio', 'N/A')} USD
Rating: {metadata.get('calificacion', 'N/A')}/5

¿Te gustaría más información?{context_hint}

[Mock - Set OPENAI_API_KEY]"""
        return response