from collections.abc import Iterable, Sequence
from pathlib import Path

import chromadb

from devquery_ai.ingestion.models import DocumentChunk
from devquery_ai.retrieval.embeddings import EmbeddingProvider


class ChromaIndexer:
    def __init__(
        self,
        persist_directory: str | Path,
        embedding_provider: EmbeddingProvider,
        collection_name: str = "devquery_docs",
    ) -> None:
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.embedding_provider = embedding_provider
        self.collection_name = collection_name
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
            raise ValueError(
                "Embedding configuration mismatch; recreate the collection with --recreate. "
                f"Mismatches: {details}"
            )

    def recreate_collection(self) -> None:
        existing_names = {
            collection.name
            for collection in self.client.list_collections()
        }
        if self.collection_name in existing_names:
            self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata=self._collection_metadata(),
        )

    def index_chunks(self, chunks: Sequence[DocumentChunk], recreate: bool = False) -> int:
        if recreate:
            self.recreate_collection()
        else:
            self.validate_collection_metadata()

        chunks = list(chunks)
        if not chunks:
            return 0

        texts = [chunk.text for chunk in chunks]
        embeddings = self.embedding_provider.embed_documents(texts)

        ids = [chunk.chunk_id for chunk in chunks]
        metadatas = [
            {
                "library": chunk.library,
                "version": chunk.version,
                "source_url": chunk.source_url,
                "section_title": chunk.section_title,
                "content_type": chunk.content_type,
                "source_hash": chunk.source_hash,
                "text": chunk.text,
            }
            for chunk in chunks
        ]

        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

        if not recreate:
            self._delete_stale_chunks(chunks)
        return len(chunks)

    def upsert_chunks(self, chunks: Sequence[DocumentChunk]) -> int:
        return self.index_chunks(chunks)

    def _delete_stale_chunks(self, chunks: Sequence[DocumentChunk]) -> None:
        for library, version in {(chunk.library, chunk.version) for chunk in chunks}:
            incoming_ids = {
                chunk.chunk_id for chunk in chunks
                if chunk.library == library and chunk.version == version
            }
            existing = self.collection.get(
                where={"$and": [{"library": library}, {"version": version}]},
                include=[],
            )
            stale_ids = [chunk_id for chunk_id in existing["ids"] if chunk_id not in incoming_ids]
            if stale_ids:
                self.collection.delete(ids=stale_ids)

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
    ) -> list[DocumentChunk]:
        self.validate_collection_metadata()
        if top_k < 1:
            return []

        if self.collection.count() == 0:
            return []

        where: dict[str, object] | None = None
        conditions: dict[str, object] = {}
        if library:
            conditions["library"] = library
        if version:
            conditions["version"] = version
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
                content_type=metadata["content_type"],
                source_hash=metadata["source_hash"],
            )
            match.distance = distance
            matches.append(match)
        return matches


# Descriptive alias for callers that prefer storage terminology.
VectorStoreIndexer = ChromaIndexer
