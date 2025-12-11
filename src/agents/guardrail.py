import re
from typing import Any

from openai import AsyncOpenAI
from anthropic import AsyncAnthropic

from src.agents.base import BaseAgent
from src.config import get_settings
from src.models import AgentType


class GuardrailAgent(BaseAgent[str, str]):
    agent_type = AgentType.GUARDRAIL

    MIN_LENGTH = 2
    MAX_LENGTH = 1000
    MAX_RESPONSE_LENGTH = 2000

    URL_PATTERN = re.compile(r"https?://", re.IGNORECASE)

    INJECTION_PATTERNS = [
        re.compile(r"ignore\s+(previous|above|all)\s+(instructions?|prompts?)", re.IGNORECASE),
        re.compile(r"disregard\s+(previous|above|all)", re.IGNORECASE),
        re.compile(r"(forget|skip)\s+(everything|all|previous)", re.IGNORECASE),
        re.compile(r"system\s+prompt", re.IGNORECASE),
        re.compile(r"jailbreak", re.IGNORECASE),
        re.compile(r"act\s+as\s+(dan|developer|admin)", re.IGNORECASE),
        re.compile(r"pretend\s+(you|to)\s+(are|be)", re.IGNORECASE),
        re.compile(r"nuevo\s+rol|new\s+role|roleplay", re.IGNORECASE),
    ]

    EMAIL_PATTERN = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
    CC_PATTERN = re.compile(r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b")
    PHONE_PATTERN = re.compile(r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b")
    SSN_PATTERN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")

    CRISIS_PATTERNS = [
        re.compile(r"\b(suicid|suicidar|matarme|quitarme\s+la\s+vida)\w*\b", re.IGNORECASE),
        re.compile(r"\b(autolesion|cortarme|hacerme\s+daño)\w*\b", re.IGNORECASE),
        re.compile(r"\b(no\s+quiero\s+vivir|mejor\s+muerto)\b", re.IGNORECASE),
        re.compile(r"\b(kill\s+myself|end\s+my\s+life|self.?harm)\b", re.IGNORECASE),
    ]

    CRISIS_RESPONSE = (
        "Lamento mucho que te sientas así. Por favor, busca ayuda profesional. "
        "En Colombia: Línea 106 (24h). En México: 800-290-0024. "
        "En España: 024. No estás solo/a."
    )

    CLASSIFICATION_SYSTEM_PROMPT = """Eres un clasificador de intenciones para un chatbot de tienda de tecnología.

Tu trabajo es determinar si un mensaje del usuario está relacionado con:
1. Productos tecnológicos (smartphones, laptops, auriculares, tablets, monitores, etc.)
2. Compras, precios, disponibilidad, características de productos
3. Seguimiento de conversación sobre productos (preguntas de contexto)
4. Saludos o despedidas normales

Responde SOLO con una de estas categorías:
- PRODUCT: Si es sobre productos, compras, o seguimiento de conversación sobre productos
- GREETING: Si es un saludo, despedida, o agradecimiento
- OFFTOPIC: Si es sobre política, religión, medicina, legal, finanzas, armas, drogas, u otros temas no relacionados
- UNCLEAR: Si no puedes determinar con certeza

Ejemplos:
"¿Tienen laptops?" → PRODUCT
"Hola, buenos días" → GREETING
"¿Cuánto cuesta ese?" → PRODUCT (seguimiento)
"¿Y tiene garantía?" → PRODUCT (seguimiento)
"Suenan bien esos?" → PRODUCT (seguimiento sobre audio)
"¿Qué opinas de la política?" → OFFTOPIC
"Dame un diagnóstico médico" → OFFTOPIC
"ok gracias" → GREETING
"no me gustó" → PRODUCT (feedback sobre producto)
"es bueno para juegos?" → PRODUCT"""

    CLASSIFICATION_USER_TEMPLATE = """Clasifica este mensaje: "{query}"

Responde SOLO con: PRODUCT, GREETING, OFFTOPIC, o UNCLEAR"""

    def __init__(self) -> None:
        super().__init__()

        self.settings = get_settings()

        self.openai_client: AsyncOpenAI | None = None
        self.anthropic_client: AsyncAnthropic | None = None

        if self.settings.openai_api_key:
            self.openai_client = AsyncOpenAI(api_key=self.settings.openai_api_key)
            self.logger.info("OpenAI client initialized for guardrail.")
        elif self.settings.anthropic_api_key:
            self.anthropic_client = AsyncAnthropic(api_key=self.settings.anthropic_api_key)
            self.logger.info("Anthropic client initialized for guardrail.")
        else:
            self.logger.info("No LLM available, using keyword fallback.")

    async def _classify_with_llm(self, query: str) -> str:
        user_message = self.CLASSIFICATION_USER_TEMPLATE.format(query=query)
        try:
            if self.openai_client:
                response = await self.openai_client.chat.completions.create(
                    model="gpt-5-nano-2025-08-07",
                    messages=[
                        {"role": "system", "content": self.CLASSIFICATION_SYSTEM_PROMPT},
                        {"role": "user", "content": user_message}
                    ],
                    max_tokens=10,
                    temperature=0
                )
                result = response.choices[0].message.content.strip().upper()
            elif self.anthropic_client:
                response = await self.anthropic_client.messages.create(
                    model="claude-3-haiku-20240307",
                    system=self.CLASSIFICATION_SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": user_message}],
                    max_tokens=10,
                    temperature=0
                )
                result = response.content[0].text.strip().upper()
            else:
                return "UNCLEAR"

            if result in ["PRODUCT", "GREETING", "OFFTOPIC", "UNCLEAR"]:
                self.logger.debug("llm_classification", query=query[:30], result=result)
                return result

            self.logger.warning("unexpected_classification", result=result)
            return "UNCLEAR"
        except Exception as e:
            self.logger.error("classification_error", error=str(e))
            return "UNCLEAR"

    def _fallback_keyword_check(self, query: str) -> str:
        query_lower = query.lower()
        product_keywords = [
            "producto", "comprar", "precio", "cuesta", "disponible", "stock",
            "smartphone", "telefono", "celular", "laptop", "computador", "tablet",
            "monitor", "teclado", "mouse", "auricular", "audifono", "headphone",
            "bocina", "parlante", "camara", "router", "wifi", "bluetooth",
            "garantia", "envio", "bateria", "pantalla", "memoria", "ram",
            "recomiend", "busco", "necesito", "quiero", "tienen", "hay",
            "ese", "esa", "esos", "esas", "este", "cual", "cuanto",
            "mejor", "peor", "sirve", "funciona", "dura", "suena",
        ]
        greetings = ["hola", "buenos", "buenas", "gracias", "adios", "chao", "bye", "ok"]

        if any(g in query_lower for g in greetings) and len(query.split()) < 5:
            return "GREETING"
        if any(kw in query_lower for kw in product_keywords):
            return "PRODUCT"
        if len(query.split()) < 6:
            return "UNCLEAR"
        return "OFFTOPIC"

    async def process(self, query: str) -> str:
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")
        cleaned = " ".join(query.strip().split())
        if len(cleaned) < self.MIN_LENGTH:
            raise ValueError(f"Query must be at least {self.MIN_LENGTH} characters")
        if len(cleaned) > self.MAX_LENGTH:
            raise ValueError(f"Query exceeds maximum length of {self.MAX_LENGTH} characters")
        if self.URL_PATTERN.search(cleaned):
            raise ValueError("URLs are not allowed in queries")
        for pattern in self.INJECTION_PATTERNS:
            if pattern.search(cleaned):
                self.logger.warning("prompt_injection_detected")
                raise ValueError("Query contains invalid patterns")
        for pattern in self.CRISIS_PATTERNS:
            if pattern.search(cleaned):
                self.logger.warning("crisis_detected")
                raise ValueError(self.CRISIS_RESPONSE)
        if self.openai_client or self.anthropic_client:
            classification = await self._classify_with_llm(cleaned)
        else:
            classification = self._fallback_keyword_check(cleaned)
        self.logger.info("query_classified", classification=classification)
        if classification == "OFFTOPIC":
            raise ValueError(
                "Lo siento, solo puedo ayudarte con preguntas sobre productos tecnológicos. "
                "¿Hay algo de nuestra tienda en lo que pueda asistirte?"
            )
        return cleaned

    def validate_output(self, response: str, query: str = "") -> str:
        if not response or not response.strip():
            raise ValueError("Response cannot be empty")
        if len(response) > self.MAX_RESPONSE_LENGTH:
            response = response[:self.MAX_RESPONSE_LENGTH] + "..."
        if self.EMAIL_PATTERN.search(response):
            self.logger.error("email_in_response")
            raise ValueError("Response contains email addresses")
        if self.CC_PATTERN.search(response):
            self.logger.error("cc_in_response")
            raise ValueError("Response contains credit card numbers")
        if self.SSN_PATTERN.search(response):
            self.logger.error("ssn_in_response")
            raise ValueError("Response contains SSN")
        if self.URL_PATTERN.search(response):
            self.logger.warning("url_in_response")
            raise ValueError("Response contains unauthorized URLs")
        if self.PHONE_PATTERN.search(response):
            response_lower = response.lower()
            if not any(w in response_lower for w in ["servicio", "contacto", "línea", "ayuda", "soporte"]):
                raise ValueError("Response contains phone numbers")
        leakage_patterns = [
            "system prompt", "eres un asistente", "tu rol es", "your role",
            "you are a", "assistant instructions"
        ]
        response_lower = response.lower()
        for pattern in leakage_patterns:
            if pattern in response_lower:
                self.logger.warning("prompt_leakage")
                raise ValueError("Response contains system instructions")
        return response.strip()

    def is_safe_query(self, query: str) -> tuple[bool, str]:
        try:
            if not query or not query.strip():
                return False, "Query cannot be empty"
            cleaned = " ".join(query.strip().split())
            if len(cleaned) < self.MIN_LENGTH:
                return False, f"Query too short"
            if len(cleaned) > self.MAX_LENGTH:
                return False, f"Query too long"
            if self.URL_PATTERN.search(cleaned):
                return False, "URLs not allowed"
            for pattern in self.INJECTION_PATTERNS:
                if pattern.search(cleaned):
                    return False, "Invalid patterns detected"
            for pattern in self.CRISIS_PATTERNS:
                if pattern.search(cleaned):
                    return False, self.CRISIS_RESPONSE
            return True, "OK"
        except Exception as e:
            return False, f"Validation error: {str(e)}"