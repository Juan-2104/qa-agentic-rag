# =============================================================================
# QA AGENTIC RAG - Paquete Principal
# =============================================================================
"""
Sistema de Preguntas y Respuestas con RAG Multi-Agente.

Este paquete implementa un pipeline RAG (Retrieval Augmented Generation) con
arquitectura multi-agente para responder preguntas sobre productos.

Arquitectura:
    - Retriever Agent: Busca documentos relevantes en el vector store
    - Responder Agent: Genera respuestas basadas en el contexto recuperado
    - Memory Agent: Mantiene el historial de conversaciones (opcional)
    - Orquestador: Coordina la comunicación entre agentes

Flujo:
    1. Usuario envía pregunta → Endpoint /query
    2. Query se encola en asyncio.Queue
    3. Worker procesa: Retriever → Responder → Callback
    4. Se notifica resultado al callback URL configurado
"""

__version__ = "1.0.0"
__author__ = "QA Agentic RAG Team"

