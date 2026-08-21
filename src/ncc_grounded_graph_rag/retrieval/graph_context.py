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
    ) -> bool:
        """Add one answer-bearing evidence candidate."""
        record = self._records_by_id.get(record_id)

        if record is None:
            return False

        if not is_answer_bearing_type(record.record_type):
            return False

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

        return True

    def _add_expansion_candidate(
        self,
        candidates: dict[
            str,
            _ContextCandidate,
        ],
        expansion_record_ids: list[str],
        record_id: str,
        source: GraphContextSource,
        seed_record_id: str,
        seed_rank: int,
        seed_score: float,
        graph_distance: int,
    ) -> None:
        """Add evidence and preserve local per-seed expansion order."""
        added = self._add_candidate(
            candidates=candidates,
            record_id=record_id,
            source=source,
            seed_record_id=seed_record_id,
            seed_rank=seed_rank,
            seed_score=seed_score,
            graph_distance=graph_distance,
        )

        if not added:
            return

        if record_id == seed_record_id:
            return

        if record_id not in expansion_record_ids:
            expansion_record_ids.append(record_id)

    def _expand_seed(
        self,
        candidates: dict[
            str,
            _ContextCandidate,
        ],
        seed_record_id: str,
        seed_rank: int,
        seed_score: float,
    ) -> list[str]:
        """Expand one seed in deterministic local-priority order."""
        expansion_record_ids: list[str] = []

        parent_id = get_parent(
            self._graph,
            seed_record_id,
        )

        if parent_id is not None:
            self._add_expansion_candidate(
                candidates=candidates,
                expansion_record_ids=(expansion_record_ids),
                record_id=parent_id,
                source="parent",
                seed_record_id=seed_record_id,
                seed_rank=seed_rank,
                seed_score=seed_score,
                graph_distance=1,
            )

        child_ids = get_children(
            self._graph,
            seed_record_id,
        )

        for child_id in child_ids:
            self._add_expansion_candidate(
                candidates=candidates,
                expansion_record_ids=(expansion_record_ids),
                record_id=child_id,
                source="child",
                seed_record_id=seed_record_id,
                seed_rank=seed_rank,
                seed_score=seed_score,
                graph_distance=1,
            )

        if parent_id is not None:
            sibling_ids = get_children(
                self._graph,
                parent_id,
            )

            for sibling_id in sibling_ids:
                if sibling_id == seed_record_id:
                    continue

                self._add_expansion_candidate(
                    candidates=candidates,
                    expansion_record_ids=(expansion_record_ids),
                    record_id=sibling_id,
                    source="sibling",
                    seed_record_id=(seed_record_id),
                    seed_rank=seed_rank,
                    seed_score=seed_score,
                    graph_distance=2,
                )

        reference_ids = get_outgoing_references(
            self._graph,
            seed_record_id,
        )

        for reference_id in reference_ids:
            self._add_expansion_candidate(
                candidates=candidates,
                expansion_record_ids=(expansion_record_ids),
                record_id=reference_id,
                source="reference",
                seed_record_id=seed_record_id,
                seed_rank=seed_rank,
                seed_score=seed_score,
                graph_distance=1,
            )

        return expansion_record_ids

    def _select_context(
        self,
        candidates: dict[
            str,
            _ContextCandidate,
        ],
        seed_record_ids: list[str],
        expansions_by_seed: dict[
            str,
            list[str],
        ],
    ) -> list[_ContextCandidate]:
        """Select seeds first, then graph evidence fairly by seed."""
        selected_record_ids: list[str] = []
        selected_set: set[str] = set()

        # Preserve all vector seeds before graph expansion.
        for seed_record_id in seed_record_ids:
            if seed_record_id not in candidates:
                continue

            if seed_record_id in selected_set:
                continue

            selected_record_ids.append(seed_record_id)

            selected_set.add(seed_record_id)

            if len(selected_record_ids) >= self._context_limit:
                return [candidates[record_id] for record_id in selected_record_ids]

        # Each seed gets at most one new graph record per round.
        cursors = {seed_record_id: 0 for seed_record_id in seed_record_ids}

        while len(selected_record_ids) < self._context_limit:
            round_added = False

            for seed_record_id in seed_record_ids:
                expansion_ids = expansions_by_seed.get(
                    seed_record_id,
                    [],
                )

                cursor = cursors[seed_record_id]

                while cursor < len(expansion_ids):
                    record_id = expansion_ids[cursor]

                    cursor += 1

                    if record_id in selected_set:
                        continue

                    if record_id not in candidates:
                        continue

                    selected_record_ids.append(record_id)

                    selected_set.add(record_id)

                    round_added = True

                    break

                cursors[seed_record_id] = cursor

                if len(selected_record_ids) >= self._context_limit:
                    break

            if not round_added:
                break

        return [candidates[record_id] for record_id in selected_record_ids]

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
        """Retrieve BGE seeds and fairly expand graph context."""
        vector_response = self._vector_retriever.search(
            query=query,
            top_k=self._seed_k,
        )

        candidates: dict[
            str,
            _ContextCandidate,
        ] = {}

        seed_record_ids: list[str] = []

        for seed in vector_response.results:
            added = self._add_candidate(
                candidates=candidates,
                record_id=seed.record_id,
                source="vector_seed",
                seed_record_id=seed.record_id,
                seed_rank=seed.rank,
                seed_score=seed.score,
                graph_distance=0,
            )

            if added and seed.record_id not in seed_record_ids:
                seed_record_ids.append(seed.record_id)

        expansions_by_seed: dict[
            str,
            list[str],
        ] = {}

        for seed in vector_response.results:
            expansions_by_seed[seed.record_id] = self._expand_seed(
                candidates=candidates,
                seed_record_id=(seed.record_id),
                seed_rank=seed.rank,
                seed_score=seed.score,
            )

        selected_candidates = self._select_context(
            candidates=candidates,
            seed_record_ids=(seed_record_ids),
            expansions_by_seed=(expansions_by_seed),
        )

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
