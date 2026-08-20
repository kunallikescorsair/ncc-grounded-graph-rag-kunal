"""Persisted vector retrieval for canonical NCC evidence."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer

from ncc_grounded_graph_rag.retrieval.lexical import (
    build_search_text,
)
from ncc_grounded_graph_rag.schemas.evidence import (
    EvidenceRecord,
)
from ncc_grounded_graph_rag.schemas.retrieval import (
    RetrievalResult,
    VectorSearchResponse,
)

DEFAULT_MODEL_NAME = "BAAI/bge-small-en-v1.5"

DEFAULT_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

type FloatArray = NDArray[np.float32]


class EmbeddingEncoder(Protocol):
    """Interface used by vector indexing and retrieval."""

    @property
    def model_name(self) -> str:
        """Return the embedding model identifier."""
        ...

    @property
    def query_prefix(self) -> str:
        """Return the retrieval instruction applied to queries."""
        ...

    def encode_documents(
        self,
        texts: list[str],
        batch_size: int = 32,
    ) -> FloatArray:
        """Encode canonical evidence documents."""
        ...

    def encode_query(
        self,
        query: str,
    ) -> FloatArray:
        """Encode one retrieval query."""
        ...


class SentenceTransformerBGEEncoder:
    """SentenceTransformers adapter for the BGE retrieval model."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        query_prefix: str = DEFAULT_QUERY_PREFIX,
        device: str | None = None,
    ) -> None:
        """Load the configured SentenceTransformers model."""
        self._model_name = model_name
        self._query_prefix = query_prefix

        self._model = SentenceTransformer(
            model_name,
            device=device,
        )

    @property
    def model_name(self) -> str:
        """Return the loaded embedding model identifier."""
        return self._model_name

    @property
    def query_prefix(self) -> str:
        """Return the query instruction used by the encoder."""
        return self._query_prefix

    def encode_documents(
        self,
        texts: list[str],
        batch_size: int = 32,
    ) -> FloatArray:
        """Encode evidence documents as normalized vectors."""
        encoded = self._model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        return np.asarray(
            encoded,
            dtype=np.float32,
        )

    def encode_query(
        self,
        query: str,
    ) -> FloatArray:
        """Encode one query using the BGE retrieval instruction."""
        prepared_query = f"{self._query_prefix}{query}"

        encoded = self._model.encode(
            [prepared_query],
            batch_size=1,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        matrix = np.asarray(
            encoded,
            dtype=np.float32,
        )

        return cast(
            FloatArray,
            matrix[0],
        )


@dataclass(frozen=True)
class VectorIndex:
    """In-memory representation of a persisted vector index."""

    record_ids: tuple[str, ...]
    embeddings: FloatArray

    model_name: str
    query_prefix: str

    @property
    def record_count(self) -> int:
        """Return number of indexed canonical records."""
        return len(self.record_ids)

    @property
    def embedding_dimension(self) -> int:
        """Return embedding dimensionality."""
        if self.embeddings.ndim != 2:
            return 0

        return int(self.embeddings.shape[1])


def _normalize_rows(
    matrix: FloatArray,
) -> FloatArray:
    """Normalize a two-dimensional embedding matrix."""
    array = np.asarray(
        matrix,
        dtype=np.float32,
    )

    if array.ndim != 2:
        raise ValueError("Document embeddings must be a 2D matrix")

    if not np.all(np.isfinite(array)):
        raise ValueError("Document embeddings contain non-finite values")

    norms = np.linalg.norm(
        array,
        axis=1,
        keepdims=True,
    )

    if np.any(norms == 0):
        raise ValueError("Document embeddings contain zero vectors")

    normalized = array / norms

    return cast(
        FloatArray,
        normalized.astype(
            np.float32,
            copy=False,
        ),
    )


def _normalize_vector(
    vector: FloatArray,
) -> FloatArray:
    """Normalize one query embedding."""
    array = np.asarray(
        vector,
        dtype=np.float32,
    )

    if array.ndim != 1:
        raise ValueError("Query embedding must be one-dimensional")

    if not np.all(np.isfinite(array)):
        raise ValueError("Query embedding contains non-finite values")

    norm = float(np.linalg.norm(array))

    if norm == 0:
        raise ValueError("Query embedding is a zero vector")

    normalized = array / norm

    return cast(
        FloatArray,
        normalized.astype(
            np.float32,
            copy=False,
        ),
    )


def build_vector_index(
    records: list[EvidenceRecord],
    encoder: EmbeddingEncoder,
    batch_size: int = 32,
) -> VectorIndex:
    """Embed canonical NCC records into a deterministic index."""
    if not records:
        raise ValueError("At least one canonical record is required")

    if batch_size < 1:
        raise ValueError("batch_size must be greater than or equal to 1")

    record_ids = tuple(record.record_id for record in records)

    if len(record_ids) != len(set(record_ids)):
        raise ValueError("Canonical record IDs must be unique")

    search_texts = [build_search_text(record) for record in records]

    raw_embeddings = encoder.encode_documents(
        search_texts,
        batch_size=batch_size,
    )

    embeddings = _normalize_rows(raw_embeddings)

    if embeddings.shape[0] != len(records):
        raise ValueError("Embedding row count does not match canonical record count")

    if embeddings.shape[1] < 1:
        raise ValueError("Embedding dimension must be greater than 0")

    return VectorIndex(
        record_ids=record_ids,
        embeddings=embeddings,
        model_name=encoder.model_name,
        query_prefix=encoder.query_prefix,
    )


def save_vector_index(
    index: VectorIndex,
    output_path: Path,
) -> None:
    """Persist a vector index without Python pickle objects."""
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        output_path,
        record_ids=np.asarray(
            index.record_ids,
            dtype=np.str_,
        ),
        embeddings=index.embeddings,
        model_name=np.asarray(
            index.model_name,
            dtype=np.str_,
        ),
        query_prefix=np.asarray(
            index.query_prefix,
            dtype=np.str_,
        ),
    )


def load_vector_index(
    index_path: Path,
) -> VectorIndex:
    """Load and structurally validate a persisted vector index."""
    if not index_path.is_file():
        raise FileNotFoundError(f"Vector index does not exist: {index_path}")

    with np.load(
        index_path,
        allow_pickle=False,
    ) as archive:
        required_keys = {
            "record_ids",
            "embeddings",
            "model_name",
            "query_prefix",
        }

        missing_keys = required_keys - set(archive.files)

        if missing_keys:
            raise ValueError("Vector index is missing fields: " + ", ".join(sorted(missing_keys)))

        raw_record_ids = np.asarray(archive["record_ids"])

        embeddings = np.asarray(
            archive["embeddings"],
            dtype=np.float32,
        )

        model_name = str(np.asarray(archive["model_name"]).item())

        query_prefix = str(np.asarray(archive["query_prefix"]).item())

    if raw_record_ids.ndim != 1:
        raise ValueError("Vector index record_ids must be one-dimensional")

    record_ids = tuple(str(record_id) for record_id in raw_record_ids)

    if len(record_ids) != len(set(record_ids)):
        raise ValueError("Vector index contains duplicate record IDs")

    normalized_embeddings = _normalize_rows(embeddings)

    if normalized_embeddings.shape[0] != len(record_ids):
        raise ValueError("Vector index embedding count does not match record ID count")

    return VectorIndex(
        record_ids=record_ids,
        embeddings=normalized_embeddings,
        model_name=model_name,
        query_prefix=query_prefix,
    )


class VectorRetriever:
    """Cosine-similarity retrieval over a persisted vector index."""

    def __init__(
        self,
        records: list[EvidenceRecord],
        index: VectorIndex,
        encoder: EmbeddingEncoder,
    ) -> None:
        """Validate and connect records, index and query encoder."""
        if encoder.model_name != index.model_name:
            raise ValueError("Query encoder model does not match the persisted vector index")

        if encoder.query_prefix != index.query_prefix:
            raise ValueError("Query encoder instruction does not match the persisted vector index")

        records_by_id = {record.record_id: record for record in records}

        if len(records_by_id) != len(records):
            raise ValueError("Canonical record IDs must be unique")

        canonical_ids = set(records_by_id)

        index_ids = set(index.record_ids)

        if canonical_ids != index_ids:
            missing_from_index = sorted(canonical_ids - index_ids)

            unexpected_in_index = sorted(index_ids - canonical_ids)

            raise ValueError(
                "Vector index does not match canonical records. "
                f"Missing={len(missing_from_index)}, "
                f"unexpected={len(unexpected_in_index)}"
            )

        self._records = tuple(records_by_id[record_id] for record_id in index.record_ids)

        self._index = index
        self._encoder = encoder

    @property
    def document_count(self) -> int:
        """Return number of indexed evidence records."""
        return self._index.record_count

    @property
    def embedding_dimension(self) -> int:
        """Return vector embedding dimensionality."""
        return self._index.embedding_dimension

    @property
    def model_name(self) -> str:
        """Return the vector model used for retrieval."""
        return self._index.model_name

    def search(
        self,
        query: str,
        top_k: int = 10,
    ) -> VectorSearchResponse:
        """Rank canonical evidence using cosine similarity."""
        if top_k < 1:
            raise ValueError("top_k must be greater than or equal to 1")

        normalized_query = " ".join(query.split())

        if not normalized_query:
            return VectorSearchResponse(
                query=query,
                model_name=self.model_name,
                top_k=top_k,
                result_count=0,
                results=[],
            )

        query_embedding = _normalize_vector(self._encoder.encode_query(normalized_query))

        if query_embedding.shape[0] != self.embedding_dimension:
            raise ValueError("Query embedding dimension does not match vector index")

        scores = self._index.embeddings @ query_embedding

        ranked_indices = sorted(
            range(len(self._records)),
            key=lambda index_position: (
                -float(scores[index_position]),
                self._records[index_position].source_order,
                self._records[index_position].record_id,
            ),
        )

        selected_indices = ranked_indices[:top_k]

        results = [
            RetrievalResult(
                rank=rank,
                record_id=(self._records[index_position].record_id),
                source_id=(self._records[index_position].source_id),
                record_type=(self._records[index_position].record_type),
                source_order=(self._records[index_position].source_order),
                score=float(scores[index_position]),
                sptc=(self._records[index_position].sptc),
                title=(self._records[index_position].title),
                citation=(self._records[index_position].citation),
                text=(self._records[index_position].text),
                matched_terms=[],
            )
            for rank, index_position in enumerate(
                selected_indices,
                start=1,
            )
        ]

        return VectorSearchResponse(
            query=query,
            model_name=self.model_name,
            top_k=top_k,
            result_count=len(results),
            results=results,
        )
