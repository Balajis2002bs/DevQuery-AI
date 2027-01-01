import uuid
from collections.abc import Iterable, Sequence
from pathlib import Path

import chromadb

from devquery_ai.config.logging import get_logger
from devquery_ai.exceptions import ConfigurationError, VectorStoreError
from devquery_ai.ingestion.models import DocumentChunk
from devquery_ai.retrieval.embeddings import EmbeddingProvider

logger = get_logger(__name__)


class ChromaIndexer:
    def __init__(
        self,
        persist_directory: str | Path,
        embedding_provider: EmbeddingProvider,
        collection_name: str = "devquery_docs",
        batch_size: int = 100,
    ) -> None:
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.embedding_provider = embedding_provider
        self.collection_name = collection_name
        if batch_size < 1:
            raise ConfigurationError("Batch size must be greater than zero")
        self.batch_size = batch_size
        self.client = chromadb.PersistentClient(path=str(persist_directory))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata=self._collection_metadata(),
        )

    def _collection_metadata(self) -> dict[str, str | int]:
        return {
            "hnsw:space": "cosine",
            "embedding_provider": getattr(self.embedding_provider, "provider_name", "unknown"),
            "embedding_model": getattr(self.embedding_provider, "model", "unknown"),
            "embedding_dimensions": getattr(self.embedding_provider, "dimensions", 0),
        }

    def validate_collection_metadata(self) -> None:
        actual = self.collection.metadata or {}
        expected = self._collection_metadata()
        mismatches = {
            key: (actual.get(key), expected[key])
            for key in ("embedding_provider", "embedding_model", "embedding_dimensions")
            if key in actual and actual[key] != expected[key]
        }
        if mismatches:
            details = ", ".join(
                f"{key}=existing:{existing!r}, requested:{requested!r}"
                for key, (existing, requested) in mismatches.items()
            )
            logger.error("Embedding configuration mismatch: %s", details)
            raise ConfigurationError(
                "Embedding configuration mismatch; recreate the collection with --recreate. "
                f"Mismatches: {details}"
            )

    def recreate_collection(self, chunks: Sequence[DocumentChunk] | None = None) -> None:
        replacement_name = f"{self.collection_name}_rebuild_{uuid.uuid4().hex[:12]}"
        replacement = self.client.get_or_create_collection(
            name=replacement_name,
            metadata=self._collection_metadata(),
        )
        try:
            if chunks:
                self._upsert_into_collection(replacement, chunks)

            existing_names = {collection.name for collection in self.client.list_collections()}
            if self.collection_name in existing_names:
                snapshot = self.collection.get(include=["documents", "metadatas", "embeddings"])
                backup_name = f"{self.collection_name}_backup_{uuid.uuid4().hex[:12]}"
                backup = self.client.get_or_create_collection(
                    name=backup_name,
                    metadata=self.collection.metadata or self._collection_metadata(),
                )
                try:
                    ids = snapshot.get("ids", [])
                    documents = snapshot.get("documents", [])
                    metadatas = snapshot.get("metadatas", [])
                    embeddings = snapshot.get("embeddings", [])
                    for start in range(0, len(ids), self.batch_size):
                        end = start + self.batch_size
                        backup.upsert(
                            ids=ids[start:end],
                            documents=documents[start:end],
                            metadatas=metadatas[start:end],
                            embeddings=embeddings[start:end],
                        )

                    self.client.delete_collection(self.collection_name)
                    self.collection = self.client.get_or_create_collection(
                        name=self.collection_name,
                        metadata=self._collection_metadata(),
                    )
                    rebuilt = replacement.get(include=["documents", "metadatas", "embeddings"])
                    rebuilt_ids = rebuilt.get("ids", [])
                    rebuilt_documents = rebuilt.get("documents", [])
                    rebuilt_metadatas = rebuilt.get("metadatas", [])
                    rebuilt_embeddings = rebuilt.get("embeddings", [])
                    for start in range(0, len(rebuilt_ids), self.batch_size):
                        end = start + self.batch_size
                        self.collection.upsert(
                            ids=rebuilt_ids[start:end],
                            documents=rebuilt_documents[start:end],
                            metadatas=rebuilt_metadatas[start:end],
                            embeddings=rebuilt_embeddings[start:end],
                        )
                except Exception:
                    if self.collection_name in {item.name for item in self.client.list_collections()}:
                        self.client.delete_collection(self.collection_name)
                    self.collection = self.client.get_or_create_collection(
                        name=self.collection_name,
                        metadata=backup.metadata or self._collection_metadata(),
                    )
                    restore = backup.get(include=["documents", "metadatas", "embeddings"])
                    restore_ids = restore.get("ids", [])
                    restore_documents = restore.get("documents", [])
                    restore_metadatas = restore.get("metadatas", [])
                    restore_embeddings = restore.get("embeddings", [])
                    for start in range(0, len(restore_ids), self.batch_size):
                        end = start + self.batch_size
                        self.collection.upsert(
                            ids=restore_ids[start:end],
                            documents=restore_documents[start:end],
                            metadatas=restore_metadatas[start:end],
                            embeddings=restore_embeddings[start:end],
                        )
                    raise
                finally:
                    if backup_name in {item.name for item in self.client.list_collections()}:
                        self.client.delete_collection(backup_name)
            else:
                if chunks:
                    rebuilt = replacement.get(include=["documents", "metadatas", "embeddings"])
                    rebuilt_ids = rebuilt.get("ids", [])
                    if len(rebuilt_ids) != len({chunk.chunk_id for chunk in chunks}):
                        raise VectorStoreError("Rebuilt collection is incomplete")
                self.collection = self.client.get_or_create_collection(
                    name=self.collection_name,
                    metadata=self._collection_metadata(),
                )
                if chunks:
                    rebuilt = replacement.get(include=["documents", "metadatas", "embeddings"])
                    rebuilt_ids = rebuilt.get("ids", [])
                    rebuilt_documents = rebuilt.get("documents", [])
                    rebuilt_metadatas = rebuilt.get("metadatas", [])
                    rebuilt_embeddings = rebuilt.get("embeddings", [])
                    for start in range(0, len(rebuilt_ids), self.batch_size):
                        end = start + self.batch_size
                        self.collection.upsert(
                            ids=rebuilt_ids[start:end],
                            documents=rebuilt_documents[start:end],
                            metadatas=rebuilt_metadatas[start:end],
                            embeddings=rebuilt_embeddings[start:end],
                        )
        except Exception as exc:
            raise VectorStoreError("Failed to safely recreate collection") from exc
        finally:
            if replacement_name in {item.name for item in self.client.list_collections()}:
                self.client.delete_collection(replacement_name)

    def _metadata(self, chunk: DocumentChunk) -> dict[str, str]:
        metadata = {
            "library": chunk.library,
            "version": chunk.version,
            "source_url": chunk.source_url,
            "section_title": chunk.section_title,
            "content_type": chunk.content_type,
            "source_hash": chunk.source_hash,
        }
        if chunk.parent_section:
            metadata["parent_section"] = chunk.parent_section
        if chunk.submodule:
            metadata["submodule"] = chunk.submodule
        if chunk.fully_qualified_name:
            metadata["fully_qualified_name"] = chunk.fully_qualified_name
        return metadata

    def _existing_embeddings(self, chunks: Sequence[DocumentChunk]) -> dict[str, list[float]]:
        ids = [chunk.chunk_id for chunk in chunks]
        if not ids:
            return {}
        existing = self.collection.get(ids=ids, include=["embeddings"])
        existing_ids = existing.get("ids", [])
        embeddings = existing.get("embeddings")
        if embeddings is None:
            return {}
        return {
            chunk_id: list(vector)
            for chunk_id, vector in zip(existing_ids, embeddings)
            if chunk_id in set(ids)
        }

    def _upsert_into_collection(
        self,
        collection: object,
        chunks: Sequence[DocumentChunk],
    ) -> int:
        chunk_list = list(chunks)
        if not chunk_list:
            return 0

        existing_embeddings = self._existing_embeddings_for_collection(collection, chunk_list)
        embeddings_by_id: dict[str, list[float]] = existing_embeddings
        missing = [chunk for chunk in chunk_list if chunk.chunk_id not in embeddings_by_id]

        for start in range(0, len(missing), self.batch_size):
            batch = missing[start : start + self.batch_size]
            vectors = self.embedding_provider.embed_documents([chunk.text for chunk in batch])
            for chunk, vector in zip(batch, vectors):
                if len(vector) != getattr(self.embedding_provider, "dimensions", len(vector)):
                    raise VectorStoreError(
                        f"Embedding dimension mismatch for chunk {chunk.chunk_id}: "
                        f"expected {getattr(self.embedding_provider, 'dimensions', len(vector))}, got {len(vector)}"
                    )
                embeddings_by_id[chunk.chunk_id] = vector

        for start in range(0, len(chunk_list), self.batch_size):
            batch = chunk_list[start : start + self.batch_size]
            collection.upsert(
                ids=[chunk.chunk_id for chunk in batch],
                embeddings=[embeddings_by_id[chunk.chunk_id] for chunk in batch],
                documents=[chunk.text for chunk in batch],
                metadatas=[self._metadata(chunk) for chunk in batch],
            )
        return len(chunk_list)

    def _existing_embeddings_for_collection(
        self,
        collection: object,
        chunks: Sequence[DocumentChunk],
    ) -> dict[str, list[float]]:
        ids = [chunk.chunk_id for chunk in chunks]
        existing = collection.get(ids=ids, include=["embeddings"])
        embeddings = existing.get("embeddings")
        if embeddings is None:
            return {}
        return {
            chunk_id: list(vector)
            for chunk_id, vector in zip(existing.get("ids", []), embeddings)
        }

    def index_chunks(self, chunks: Sequence[DocumentChunk], recreate: bool = False) -> int:
        try:
            if recreate:
                chunk_list = list(chunks)
                self.recreate_collection(chunk_list)
                return len(chunk_list)
            self.validate_collection_metadata()
            return self.upsert_chunks(chunks)
        except (ConfigurationError, VectorStoreError):
            raise
        except Exception as exc:
            logger.exception("Failed to index documentation chunks")
            raise VectorStoreError("Failed to index documentation chunks") from exc

    def upsert_chunks(self, chunks: Sequence[DocumentChunk]) -> int:
        """Incremental update: never removes chunks not present in this batch."""
        self.validate_collection_metadata()
        try:
            return self._upsert_into_collection(self.collection, chunks)
        except VectorStoreError:
            raise
        except Exception as exc:
            logger.exception("Failed to upsert documentation chunks")
            raise VectorStoreError("Failed to upsert documentation chunks") from exc

    def sync_library(self, chunks: Sequence[DocumentChunk], library: str, version: str) -> int:
        """Synchronize a complete library/version snapshot without touching other scopes."""
        self.validate_collection_metadata()
        chunk_list = list(chunks)
        if any(chunk.library != library or chunk.version != version for chunk in chunk_list):
            raise VectorStoreError("sync_library received chunks outside the requested library/version")

        try:
            incoming_ids = {chunk.chunk_id for chunk in chunk_list}
            existing = self.collection.get(
                where={"$and": [{"library": library}, {"version": version}]},
                include=[],
            )

            self._upsert_into_collection(self.collection, chunk_list)

            stale_ids = [chunk_id for chunk_id in existing.get("ids", []) if chunk_id not in incoming_ids]
            if stale_ids:
                self.collection.delete(ids=stale_ids)
            return len(chunk_list)
        except (ConfigurationError, VectorStoreError):
            raise
        except Exception as exc:
            logger.exception("Failed to synchronize library %s %s", library, version)
            raise VectorStoreError("Failed to synchronize library/version") from exc

    def index_jsonl(self, paths: Iterable[str | Path], recreate: bool = False) -> int:
        chunks: list[DocumentChunk] = []
        for path in paths:
            for line in Path(path).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    chunks.append(DocumentChunk.model_validate_json(line))
        return self.index_chunks(chunks, recreate=recreate)

    def search(
        self,
        query: str,
        top_k: int = 5,
        library: str | None = None,
        version: str | None = None,
        submodule: str | None = None,
    ) -> list[DocumentChunk]:
        self.validate_collection_metadata()
        if top_k < 1:
            return []
        if self.collection.count() == 0:
            return []

        conditions: dict[str, object] = {}
        if library:
            conditions["library"] = library
        if version:
            conditions["version"] = version
        where: dict[str, object] | None = None
        if len(conditions) == 1:
            where = conditions
        elif len(conditions) > 1:
            where = {"$and": [{key: value} for key, value in conditions.items()]}

        result = self.collection.query(
            query_embeddings=[self.embedding_provider.embed_query(query)],
            n_results=min(top_k, max(1, self.collection.count())),
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        matches: list[DocumentChunk] = []
        ids = result.get("ids", [[]])[0]
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        for chunk_id, document, metadata, distance in zip(ids, documents, metadatas, distances):
            match = DocumentChunk(
                chunk_id=chunk_id,
                text=document,
                library=metadata["library"],
                version=metadata["version"],
                source_url=metadata["source_url"],
                section_title=metadata["section_title"],
                parent_section=metadata.get("parent_section"),
                submodule=metadata.get("submodule"),
                fully_qualified_name=metadata.get("fully_qualified_name"),
                content_type=metadata["content_type"],
                source_hash=metadata["source_hash"],
            )
            match.distance = distance
            matches.append(match)
        return matches

    def get_chunks(
        self,
        library: str | None = None,
        version: str | None = None,
        submodule: str | None = None,
    ) -> list[DocumentChunk]:
        """Return indexed chunks matching metadata filters for lexical retrieval."""
        if self.collection.count() == 0:
            return []

        conditions: dict[str, str] = {}
        if library:
            conditions["library"] = library
        if version:
            conditions["version"] = version

        where: dict[str, object] | None = None
        if len(conditions) == 1:
            where = conditions
        elif len(conditions) > 1:
            where = {"$and": [{key: value} for key, value in conditions.items()]}

        result = self.collection.get(where=where, include=["documents", "metadatas"])
        chunks: list[DocumentChunk] = []
        for chunk_id, document, metadata in zip(
            result.get("ids", []),
            result.get("documents", []),
            result.get("metadatas", []),
        ):
            chunks.append(DocumentChunk(
                chunk_id=chunk_id,
                text=document,
                library=metadata["library"],
                version=metadata["version"],
                source_url=metadata["source_url"],
                section_title=metadata["section_title"],
                parent_section=metadata.get("parent_section"),
                submodule=metadata.get("submodule"),
                fully_qualified_name=metadata.get("fully_qualified_name"),
                content_type=metadata["content_type"],
                source_hash=metadata["source_hash"],
            ))
        return chunks


VectorStoreIndexer = ChromaIndexer
