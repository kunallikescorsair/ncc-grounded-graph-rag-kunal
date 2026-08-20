"""Hybrid lexical/vector retrieval using Reciprocal Rank Fusion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from ncc_grounded_graph_rag.schemas.retrieval import (
    HybridRetrievalResult,
    HybridSearchResponse,
    LexicalSearchResponse,
    RetrievalResult,
    VectorSearchResponse,
)

DEFAULT_RRF_K = 60
DEFAULT_CANDIDATE_K = 50


class LexicalSearchBackend(Protocol):
    """Interface required from a lexical retriever."""

    def search(
        self,
        query: str,
        top_k: int = 10,
    ) -> LexicalSearchResponse:
        """Return ranked lexical search results."""
        ...


class VectorSearchBackend(Protocol):
    """Interface required from a vector retriever."""

    def search(
        self,
        query: str,
        top_k: int = 10,
    ) -> VectorSearchResponse:
        """Return ranked vector search results."""
        ...


@dataclass
class _FusionCandidate:
    """Internal state for one RRF candidate."""

    result: RetrievalResult

    lexical_rank: int | None = None
    vector_rank: int | None = None

    lexical_score: float | None = None
    vector_score: float | None = None

    rrf_score: float = 0.0

    @property
    def best_component_rank(self) -> int:
        """Return the best rank assigned by either retriever."""
        ranks = [
            rank
            for rank in (
                self.lexical_rank,
                self.vector_rank,
            )
            if rank is not None
        ]

        if not ranks:
            raise ValueError("Fusion candidate has no component rank")

        return min(ranks)


class HybridRetriever:
    """Fuse BM25 and vector rankings with deterministic RRF."""

    def __init__(
        self,
        lexical_retriever: LexicalSearchBackend,
        vector_retriever: VectorSearchBackend,
        rrf_k: int = DEFAULT_RRF_K,
        candidate_k: int = DEFAULT_CANDIDATE_K,
    ) -> None:
        """Configure the hybrid retrieval pipeline."""
        if rrf_k < 1:
            raise ValueError("rrf_k must be greater than or equal to 1")

        if candidate_k < 1:
            raise ValueError("candidate_k must be greater than or equal to 1")

        self._lexical_retriever = lexical_retriever
        self._vector_retriever = vector_retriever

        self._rrf_k = rrf_k
        self._candidate_k = candidate_k

    @property
    def rrf_k(self) -> int:
        """Return the configured RRF ranking constant."""
        return self._rrf_k

    @property
    def candidate_k(self) -> int:
        """Return candidates requested from each retriever."""
        return self._candidate_k

    def _rrf_contribution(
        self,
        rank: int,
    ) -> float:
        """Calculate the RRF contribution of one component rank."""
        return 1.0 / (self._rrf_k + rank)

    def _add_lexical_results(
        self,
        candidates: dict[
            str,
            _FusionCandidate,
        ],
        results: list[RetrievalResult],
    ) -> None:
        """Add BM25 candidates and their RRF contributions."""
        for result in results:
            candidate = candidates.get(result.record_id)

            if candidate is None:
                candidate = _FusionCandidate(result=result)

                candidates[result.record_id] = candidate

            candidate.lexical_rank = result.rank

            candidate.lexical_score = result.score

            candidate.rrf_score += self._rrf_contribution(result.rank)

    def _add_vector_results(
        self,
        candidates: dict[
            str,
            _FusionCandidate,
        ],
        results: list[RetrievalResult],
    ) -> None:
        """Add vector candidates and their RRF contributions."""
        for result in results:
            candidate = candidates.get(result.record_id)

            if candidate is None:
                candidate = _FusionCandidate(result=result)

                candidates[result.record_id] = candidate

            candidate.vector_rank = result.rank

            candidate.vector_score = result.score

            candidate.rrf_score += self._rrf_contribution(result.rank)

    @staticmethod
    def _candidate_sort_key(
        candidate: _FusionCandidate,
    ) -> tuple[
        float,
        int,
        int,
        str,
    ]:
        """Return deterministic ordering for fused candidates."""
        return (
            -candidate.rrf_score,
            candidate.best_component_rank,
            candidate.result.source_order,
            candidate.result.record_id,
        )

    @staticmethod
    def _to_result(
        candidate: _FusionCandidate,
        rank: int,
    ) -> HybridRetrievalResult:
        """Convert internal fusion state to public result schema."""
        result = candidate.result

        return HybridRetrievalResult(
            rank=rank,
            record_id=result.record_id,
            source_id=result.source_id,
            record_type=result.record_type,
            source_order=result.source_order,
            score=candidate.rrf_score,
            sptc=result.sptc,
            title=result.title,
            citation=result.citation,
            text=result.text,
            matched_terms=result.matched_terms,
            lexical_rank=(candidate.lexical_rank),
            vector_rank=(candidate.vector_rank),
            lexical_score=(candidate.lexical_score),
            vector_score=(candidate.vector_score),
        )

    def search(
        self,
        query: str,
        top_k: int = 10,
    ) -> HybridSearchResponse:
        """Retrieve and fuse BM25 and vector candidates."""
        if top_k < 1:
            raise ValueError("top_k must be greater than or equal to 1")

        if top_k > self._candidate_k:
            raise ValueError("top_k cannot exceed candidate_k")

        lexical_response = self._lexical_retriever.search(
            query=query,
            top_k=self._candidate_k,
        )

        vector_response = self._vector_retriever.search(
            query=query,
            top_k=self._candidate_k,
        )

        candidates: dict[
            str,
            _FusionCandidate,
        ] = {}

        self._add_lexical_results(
            candidates,
            lexical_response.results,
        )

        self._add_vector_results(
            candidates,
            vector_response.results,
        )

        ranked_candidates = sorted(
            candidates.values(),
            key=self._candidate_sort_key,
        )

        selected_candidates = ranked_candidates[:top_k]

        results = [
            self._to_result(
                candidate=candidate,
                rank=rank,
            )
            for rank, candidate in enumerate(
                selected_candidates,
                start=1,
            )
        ]

        return HybridSearchResponse(
            query=query,
            top_k=top_k,
            candidate_k=self._candidate_k,
            rrf_k=self._rrf_k,
            lexical_result_count=(lexical_response.result_count),
            vector_result_count=(vector_response.result_count),
            result_count=len(results),
            results=results,
        )
