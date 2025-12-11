import json
import os
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer

from src.config import get_settings
from src.logger import LoggerMixin
from src.models import Document, RetrievalResult


class VectorStore(LoggerMixin):
    """
    Handles semantic storage and retrieval of documents using embeddings.
    """

    def __init__(self) -> None:
        self.settings = get_settings()

        self.logger.info(
            "Loading embedding model",
            model=self.settings.embedding_model
        )
        self.embedding_model = SentenceTransformer(self.settings.embedding_model)

        vector_store_path = Path(self.settings.vector_store_path)
        vector_store_path.mkdir(parents=True, exist_ok=True)
        self.chroma_client = chromadb.PersistentClient(
            path=str(vector_store_path),
            settings=ChromaSettings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        self.collection = self.chroma_client.get_or_create_collection(
            name="products",
            metadata={
                "description": "QA products collection",
                "hnsw:space": "cosine"
            }
        )
        self.logger.info(
            "Vector store initialized",
            collection="products",
            path=str(vector_store_path)
        )

    def _document_to_text(self, doc_data: dict[str, Any]) -> str:
        """
        Converts the input dictionary into a flat text that will be embedded.
        """
        nombre = doc_data.get("nombre", "")
        categoria = doc_data.get("categoria", "")
        descripcion = doc_data.get("descripcion", "")
        specs = doc_data.get("especificaciones", {})
        specs_text = ". ".join(
            f"{k}: {v}" for k, v in specs.items()
        ) if specs else ""
        tags = doc_data.get("tags", [])
        tags_text = ", ".join(tags) if tags else ""
        precio = doc_data.get("precio", 0)
        moneda = doc_data.get("moneda", "USD")
        precio_text = f"Precio: {precio} {moneda}"

        text_parts = [
            f"Producto: {nombre}",
            f"Categoría: {categoria}",
            f"Descripción: {descripcion}",
            f"Especificaciones: {specs_text}",
            f"Tags: {tags_text}",
            precio_text
        ]
        return "\n".join(part for part in text_parts if part.split(": ", 1)[-1])

    def load_documents_from_directory(self, directory: str = "data/products") -> int:
        """
        Loads all JSON product documents from a directory, creates embeddings,
        and indexes them in the vector store.
        """
        docs_path = Path(directory)
        if not docs_path.exists():
            self.logger.warning(
                "Documents directory does not exist",
                path=str(docs_path)
            )
            return 0

        json_files = list(docs_path.glob("*.json"))

        if not json_files:
            self.logger.warning(
                "No JSON documents found",
                path=str(docs_path)
            )
            return 0

        self.logger.info(
            "Loading documents",
            count=len(json_files),
            path=str(docs_path)
        )

        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, Any]] = []
        embeddings: list[list[float]] = []

        for json_file in json_files:
            try:
                with open(json_file, "r", encoding="utf-8") as f:
                    doc_data = json.load(f)
                doc_id = doc_data.get("id", json_file.stem)
                existing = self.collection.get(ids=[doc_id])
                if existing["ids"]:
                    self.logger.debug(
                        "Document already exists, skipping",
                        doc_id=doc_id
                    )
                    continue

                text = self._document_to_text(doc_data)
                embedding = self.embedding_model.encode(text).tolist()
                metadata = {
                    "nombre": doc_data.get("nombre", ""),
                    "categoria": doc_data.get("categoria", ""),
                    "precio": float(doc_data.get("precio", 0)),
                    "stock": int(doc_data.get("stock", 0)),
                    "calificacion": float(doc_data.get("calificacion", 0)),
                }
                ids.append(doc_id)
                documents.append(text)
                metadatas.append(metadata)
                embeddings.append(embedding)
                self.logger.debug(
                    "Document processed",
                    doc_id=doc_id,
                    nombre=metadata["nombre"]
                )
            except Exception as e:
                self.logger.error(
                    "Error loading document",
                    file=str(json_file),
                    error=str(e)
                )

        if ids:
            self.collection.add(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
                embeddings=embeddings
            )
            self.logger.info(
                "Documents indexed successfully",
                count=len(ids)
            )
        return len(ids)

    def search(
        self,
        query: str,
        top_k: int | None = None,
        min_score: float | None = None
    ) -> list[RetrievalResult]:
        """
        Search for similar documents to the input query.
        """
        top_k = top_k or self.settings.retriever_top_k
        min_score = min_score or self.settings.similarity_threshold

        self.logger.info(
            "Searching documents",
            query=query[:50] + "..." if len(query) > 50 else query,
            top_k=top_k
        )

        query_embedding = self.embedding_model.encode(query).tolist()

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )

        retrieval_results: list[RetrievalResult] = []

        if results["ids"] and results["ids"][0]:
            for i, doc_id in enumerate(results["ids"][0]):
                distance = results["distances"][0][i] if results["distances"] else 0
                score = 1 - (distance / 2)
                if score < min_score:
                    continue
                document = Document(
                    id=doc_id,
                    content=results["documents"][0][i] if results["documents"] else "",
                    metadata=results["metadatas"][0][i] if results["metadatas"] else {}
                )
                retrieval_results.append(
                    RetrievalResult(
                        document=document,
                        score=round(score, 4),
                        rank=i + 1
                    )
                )

        self.logger.info(
            "Search completed",
            results_count=len(retrieval_results),
            top_score=retrieval_results[0].score if retrieval_results else 0
        )
        return retrieval_results

    def get_collection_stats(self) -> dict[str, Any]:
        """
        Returns collection information and document count.
        """
        count = self.collection.count()
        return {
            "collection_name": "products",
            "document_count": count,
            "embedding_model": self.settings.embedding_model,
            "vector_store_path": self.settings.vector_store_path
        }

    def reset(self) -> None:
        """
        Deletes all documents in the collection. Use only for development/testing.
        """
        self.logger.warning("Resetting products collection")
        self.chroma_client.delete_collection("products")
        self.collection = self.chroma_client.get_or_create_collection(
            name="products",
            metadata={
                "description": "QA products collection",
                "hnsw:space": "cosine"
            }
        )


_vector_store: VectorStore | None = None


def get_vector_store() -> VectorStore:
    """
    Returns the singleton instance of the vector store.
    """
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore()
        _vector_store.load_documents_from_directory()
    return _vector_store

