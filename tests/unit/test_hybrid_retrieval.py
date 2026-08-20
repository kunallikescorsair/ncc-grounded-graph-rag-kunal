"""Tests for hybrid Reciprocal Rank Fusion retrieval."""

from pathlib import Path

import pytest

from ncc_grounded_graph_rag.ingestion.ncc_parser import (
    parse_canonical_records,
)
from ncc_grounded_graph_rag.retrieval.hybrid import (
    HybridRetriever,
)
from ncc_grounded_graph_rag.schemas.evidence import (
    EvidenceRecord,
)
from ncc_grounded_graph_rag.schemas.retrieval import (
    LexicalSearchResponse,
    RetrievalResult,
    VectorSearchResponse,
)

_SAMPLE_XML = """
<ncc-volume id="volume-1" title="Test Volume">
  <ncc-section id="section-1">
    <sptc>A</sptc>
    <title>General provisions</title>

    <clause id="clause-a">
      <sptc>A1G1</sptc>
      <title>Alpha provision</title>
      <content>
        <p>Alpha evidence.</p>
      </content>
    </clause>

    <clause id="clause-b">
      <sptc>A1G2</sptc>
      <title>Beta provision</title>
      <content>
        <p>Beta evidence.</p>
      </content>
    </clause>

    <clause id="clause-c">
      <sptc>A1G3</sptc>
      <title>Gamma provision</title>
      <content>
        <p>Gamma evidence.</p>
      </content>
    </clause>

    <clause id="clause-d">
      <sptc>A1G4</sptc>
      <title>Delta provision</title>
      <content>
        <p>Delta evidence.</p>
      </content>
    </clause>
  </ncc-section>
</ncc-volume>
""".strip()


def make_result(
    record: EvidenceRecord,
    rank: int,
    score: float,
    matched_terms: list[str] | None = None,
) -> RetrievalResult:
    """Build one reusable retrieval result."""
    return RetrievalResult(
        rank=rank,
        record_id=record.record_id,
        source_id=record.source_id,
        record_type=record.record_type,
        source_order=record.source_order,
        score=score,
        sptc=record.sptc,
        title=record.title,
        citation=record.citation,
        text=record.text,
        matched_terms=(matched_terms if matched_terms is not None else []),
    )


class StubLexicalRetriever:
    """Deterministic lexical backend for RRF tests."""

    def __init__(
        self,
        results: list[RetrievalResult],
    ) -> None:
        """Store fixed lexical results."""
        self._results = results
        self.requested_top_k: int | None = None

    def search(
        self,
        query: str,
        top_k: int = 10,
    ) -> LexicalSearchResponse:
        """Return fixed lexical results."""
        self.requested_top_k = top_k

        selected = self._results[:top_k]

        return LexicalSearchResponse(
            query=query,
            normalized_query_terms=(query.lower().split()),
            top_k=top_k,
            result_count=len(selected),
            results=selected,
        )


class StubVectorRetriever:
    """Deterministic vector backend for RRF tests."""

    def __init__(
        self,
        results: list[RetrievalResult],
    ) -> None:
        """Store fixed vector results."""
        self._results = results
        self.requested_top_k: int | None = None

    def search(
        self,
        query: str,
        top_k: int = 10,
    ) -> VectorSearchResponse:
        """Return fixed vector results."""
        self.requested_top_k = top_k

        selected = self._results[:top_k]

        return VectorSearchResponse(
            query=query,
            model_name="fake-vector-model",
            top_k=top_k,
            result_count=len(selected),
            results=selected,
        )


def load_test_records(
    tmp_path: Path,
) -> dict[str, EvidenceRecord]:
    """Parse reusable canonical evidence records."""
    xml_path = tmp_path / "contents.xml"

    xml_path.write_text(
        _SAMPLE_XML,
        encoding="utf-8",
    )

    records = parse_canonical_records(xml_path)

    return {record.record_id: record for record in records}


def test_rrf_rewards_agreement_between_retrievers(
    tmp_path: Path,
) -> None:
    """Evidence ranked highly by both systems should rise."""
    records = load_test_records(tmp_path)

    lexical = StubLexicalRetriever(
        [
            make_result(
                records["clause-a"],
                rank=1,
                score=10.0,
            ),
            make_result(
                records["clause-b"],
                rank=2,
                score=9.0,
            ),
            make_result(
                records["clause-c"],
                rank=3,
                score=8.0,
            ),
        ]
    )

    vector = StubVectorRetriever(
        [
            make_result(
                records["clause-b"],
                rank=1,
                score=0.90,
            ),
            make_result(
                records["clause-c"],
                rank=2,
                score=0.80,
            ),
            make_result(
                records["clause-a"],
                rank=3,
                score=0.70,
            ),
        ]
    )

    retriever = HybridRetriever(
        lexical_retriever=lexical,
        vector_retriever=vector,
    )

    response = retriever.search(
        "test query",
        top_k=3,
    )

    assert response.results[0].record_id == "clause-b"


def test_hybrid_result_preserves_component_metadata(
    tmp_path: Path,
) -> None:
    """Fused results should expose both component rankings."""
    records = load_test_records(tmp_path)

    lexical = StubLexicalRetriever(
        [
            make_result(
                records["clause-b"],
                rank=2,
                score=7.5,
                matched_terms=["beta"],
            )
        ]
    )

    vector = StubVectorRetriever(
        [
            make_result(
                records["clause-b"],
                rank=1,
                score=0.88,
            )
        ]
    )

    retriever = HybridRetriever(
        lexical_retriever=lexical,
        vector_retriever=vector,
    )

    response = retriever.search(
        "beta",
        top_k=1,
    )

    result = response.results[0]

    assert result.lexical_rank == 2
    assert result.vector_rank == 1

    assert result.lexical_score == 7.5
    assert result.vector_score == 0.88

    assert result.matched_terms == ["beta"]


def test_single_source_candidates_are_retained(
    tmp_path: Path,
) -> None:
    """Candidates need not appear in both retrieval systems."""
    records = load_test_records(tmp_path)

    lexical = StubLexicalRetriever(
        [
            make_result(
                records["clause-a"],
                rank=1,
                score=10.0,
            )
        ]
    )

    vector = StubVectorRetriever(
        [
            make_result(
                records["clause-b"],
                rank=1,
                score=0.90,
            )
        ]
    )

    retriever = HybridRetriever(
        lexical_retriever=lexical,
        vector_retriever=vector,
    )

    response = retriever.search(
        "test",
        top_k=2,
    )

    assert {result.record_id for result in response.results} == {
        "clause-a",
        "clause-b",
    }


def test_equal_rrf_scores_use_source_order(
    tmp_path: Path,
) -> None:
    """Equal fused scores should be deterministically ordered."""
    records = load_test_records(tmp_path)

    lexical = StubLexicalRetriever(
        [
            make_result(
                records["clause-a"],
                rank=1,
                score=10.0,
            )
        ]
    )

    vector = StubVectorRetriever(
        [
            make_result(
                records["clause-b"],
                rank=1,
                score=0.90,
            )
        ]
    )

    retriever = HybridRetriever(
        lexical_retriever=lexical,
        vector_retriever=vector,
    )

    response = retriever.search(
        "test",
        top_k=2,
    )

    assert [result.record_id for result in response.results] == [
        "clause-a",
        "clause-b",
    ]


def test_candidate_k_is_used_for_both_backends(
    tmp_path: Path,
) -> None:
    """Hybrid retrieval should request the configured pool size."""
    records = load_test_records(tmp_path)

    lexical = StubLexicalRetriever(
        [
            make_result(
                records["clause-a"],
                rank=1,
                score=10.0,
            )
        ]
    )

    vector = StubVectorRetriever(
        [
            make_result(
                records["clause-a"],
                rank=1,
                score=0.90,
            )
        ]
    )

    retriever = HybridRetriever(
        lexical_retriever=lexical,
        vector_retriever=vector,
        candidate_k=7,
    )

    retriever.search(
        "test",
        top_k=1,
    )

    assert lexical.requested_top_k == 7

    assert vector.requested_top_k == 7


def test_invalid_hybrid_parameters_are_rejected(
    tmp_path: Path,
) -> None:
    """Invalid RRF and ranking parameters should fail clearly."""
    records = load_test_records(tmp_path)

    lexical = StubLexicalRetriever(
        [
            make_result(
                records["clause-a"],
                rank=1,
                score=10.0,
            )
        ]
    )

    vector = StubVectorRetriever(
        [
            make_result(
                records["clause-a"],
                rank=1,
                score=0.90,
            )
        ]
    )

    with pytest.raises(
        ValueError,
        match="rrf_k",
    ):
        HybridRetriever(
            lexical_retriever=lexical,
            vector_retriever=vector,
            rrf_k=0,
        )

    with pytest.raises(
        ValueError,
        match="candidate_k",
    ):
        HybridRetriever(
            lexical_retriever=lexical,
            vector_retriever=vector,
            candidate_k=0,
        )

    retriever = HybridRetriever(
        lexical_retriever=lexical,
        vector_retriever=vector,
        candidate_k=5,
    )

    with pytest.raises(
        ValueError,
        match="top_k",
    ):
        retriever.search(
            "test",
            top_k=0,
        )

    with pytest.raises(
        ValueError,
        match="candidate_k",
    ):
        retriever.search(
            "test",
            top_k=6,
        )
