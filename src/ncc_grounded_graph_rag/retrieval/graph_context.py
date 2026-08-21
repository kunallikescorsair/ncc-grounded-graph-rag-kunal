"""Graph-aware expansion of retrieved NCC evidence."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from ncc_grounded_graph_rag.graph.builder import (
    NCCGraph,
)
from ncc_grounded_graph_rag.graph.traversal import (
    get_children,
    get_outgoing_references,
    get_parent,
)
from ncc_grounded_graph_rag.retrieval.scope import (
    is_answer_bearing_type,
)
from ncc_grounded_graph_rag.schemas.evidence import (
    EvidenceRecord,
)
from ncc_grounded_graph_rag.schemas.retrieval import (
    GraphContextEvidence,
    GraphContextOrigin,
    GraphContextSearchResponse,
    GraphContextSource,
    VectorSearchResponse,
)

DEFAULT_SEED_K = 5
DEFAULT_CONTEXT_LIMIT = 20


class VectorSearchBackend(Protocol):
    """Vector retrieval interface required by graph expansion."""

    def search(
        self,
        query: str,
        top_k: int = 10,
    ) -> VectorSearchResponse:
        """Return ranked vector evidence."""
        ...


@dataclass
class _ContextCandidate:
    """Internal graph-context candidate."""

    record: EvidenceRecord

    origins: list[GraphContextOrigin] = field(default_factory=list)

    def add_origin(
        self,
        origin: GraphContextOrigin,
    ) -> None:
        """Add provenance unless the exact origin already exists."""
        origin_key = (
            origin.source,
            origin.seed_record_id,
            origin.seed_rank,
            origin.graph_distance,
        )

        existing_keys = {
            (
                existing.source,
                existing.seed_record_id,
                existing.seed_rank,
                existing.graph_distance,
            )
            for existing in self.origins
        }

        if origin_key not in existing_keys:
            self.origins.append(origin)


_SOURCE_PRIORITY: dict[
    GraphContextSource,
    int,
] = {
    "vector_seed": 0,
    "parent": 1,
    "child": 2,
    "sibling": 3,
    "reference": 4,
}


class GraphContextRetriever:
    """Expand BGE seed evidence through the NCC knowledge graph."""

    def __init__(
        self,
        records: list[EvidenceRecord],
        graph: NCCGraph,
        vector_retriever: VectorSearchBackend,
        seed_k: int = DEFAULT_SEED_K,
        context_limit: int = DEFAULT_CONTEXT_LIMIT,
    ) -> None:
        """Configure bounded graph-aware context expansion."""
        if seed_k < 1:
            raise ValueError("seed_k must be greater than or equal to 1")

        if context_limit < seed_k:
            raise ValueError("context_limit must be greater than or equal to seed_k")

        records_by_id = {record.record_id: record for record in records}

        if len(records_by_id) != len(records):
            raise ValueError("Canonical record IDs must be unique")

        self._records_by_id = records_by_id
        self._graph = graph
        self._vector_retriever = vector_retriever
        self._seed_k = seed_k
        self._context_limit = context_limit

    @property
    def seed_k(self) -> int:
        """Return number of vector seeds requested."""
        return self._seed_k

    @property
    def context_limit(self) -> int:
        """Return maximum final context records."""
        return self._context_limit

    def _add_candidate(
        self,
        candidates: dict[
            str,
            _ContextCandidate,
        ],
        record_id: str,
        source: GraphContextSource,
        seed_record_id: str,
        seed_rank: int,
        seed_score: float,
        graph_distance: int,
    ) -> None:
        """Add one answer-bearing evidence candidate."""
        record = self._records_by_id.get(record_id)

        if record is None:
            return

        if not is_answer_bearing_type(record.record_type):
            return

        candidate = candidates.get(record_id)

        if candidate is None:
            candidate = _ContextCandidate(record=record)

            candidates[record_id] = candidate

        candidate.add_origin(
            GraphContextOrigin(
                source=source,
                seed_record_id=seed_record_id,
                seed_rank=seed_rank,
                seed_score=seed_score,
                graph_distance=graph_distance,
            )
        )

    def _expand_seed(
        self,
        candidates: dict[
            str,
            _ContextCandidate,
        ],
        seed_record_id: str,
        seed_rank: int,
        seed_score: float,
    ) -> None:
        """Expand one seed through controlled graph relations."""
        parent_id = get_parent(
            self._graph,
            seed_record_id,
        )

        if parent_id is not None:
            self._add_candidate(
                candidates=candidates,
                record_id=parent_id,
                source="parent",
                seed_record_id=seed_record_id,
                seed_rank=seed_rank,
                seed_score=seed_score,
                graph_distance=1,
            )

            sibling_ids = get_children(
                self._graph,
                parent_id,
            )

            for sibling_id in sibling_ids:
                if sibling_id == seed_record_id:
                    continue

                self._add_candidate(
                    candidates=candidates,
                    record_id=sibling_id,
                    source="sibling",
                    seed_record_id=seed_record_id,
                    seed_rank=seed_rank,
                    seed_score=seed_score,
                    graph_distance=2,
                )

        child_ids = get_children(
            self._graph,
            seed_record_id,
        )

        for child_id in child_ids:
            self._add_candidate(
                candidates=candidates,
                record_id=child_id,
                source="child",
                seed_record_id=seed_record_id,
                seed_rank=seed_rank,
                seed_score=seed_score,
                graph_distance=1,
            )

        reference_ids = get_outgoing_references(
            self._graph,
            seed_record_id,
        )

        for reference_id in reference_ids:
            self._add_candidate(
                candidates=candidates,
                record_id=reference_id,
                source="reference",
                seed_record_id=seed_record_id,
                seed_rank=seed_rank,
                seed_score=seed_score,
                graph_distance=1,
            )

    @staticmethod
    def _candidate_sort_key(
        candidate: _ContextCandidate,
    ) -> tuple[
        int,
        int,
        int,
        int,
        str,
    ]:
        """Rank seeds first, then nearby graph evidence."""
        best_seed_rank = min(origin.seed_rank for origin in candidate.origins)

        best_distance = min(origin.graph_distance for origin in candidate.origins)

        best_source_priority = min(_SOURCE_PRIORITY[origin.source] for origin in candidate.origins)

        is_not_seed = int(not any(origin.source == "vector_seed" for origin in candidate.origins))

        return (
            is_not_seed,
            best_seed_rank,
            best_distance,
            best_source_priority,
            candidate.record.record_id,
        )

    @staticmethod
    def _sorted_origins(
        origins: list[GraphContextOrigin],
    ) -> list[GraphContextOrigin]:
        """Return deterministic provenance ordering."""
        return sorted(
            origins,
            key=lambda origin: (
                origin.seed_rank,
                origin.graph_distance,
                _SOURCE_PRIORITY[origin.source],
                origin.seed_record_id,
            ),
        )

    def search(
        self,
        query: str,
    ) -> GraphContextSearchResponse:
        """Retrieve BGE seeds and expand their graph context."""
        vector_response = self._vector_retriever.search(
            query=query,
            top_k=self._seed_k,
        )

        candidates: dict[
            str,
            _ContextCandidate,
        ] = {}

        for seed in vector_response.results:
            self._add_candidate(
                candidates=candidates,
                record_id=seed.record_id,
                source="vector_seed",
                seed_record_id=seed.record_id,
                seed_rank=seed.rank,
                seed_score=seed.score,
                graph_distance=0,
            )

        for seed in vector_response.results:
            self._expand_seed(
                candidates=candidates,
                seed_record_id=seed.record_id,
                seed_rank=seed.rank,
                seed_score=seed.score,
            )

        ranked_candidates = sorted(
            candidates.values(),
            key=self._candidate_sort_key,
        )

        selected_candidates = ranked_candidates[: self._context_limit]

        evidence = [
            GraphContextEvidence(
                record_id=(candidate.record.record_id),
                record_type=(candidate.record.record_type),
                source_order=(candidate.record.source_order),
                sptc=(candidate.record.sptc),
                title=(candidate.record.title),
                citation=(candidate.record.citation),
                text=(candidate.record.text),
                origins=(self._sorted_origins(candidate.origins)),
            )
            for candidate in selected_candidates
        ]

        return GraphContextSearchResponse(
            query=query,
            seed_k=self._seed_k,
            context_limit=self._context_limit,
            seed_count=(vector_response.result_count),
            context_count=len(evidence),
            evidence=evidence,
        )
