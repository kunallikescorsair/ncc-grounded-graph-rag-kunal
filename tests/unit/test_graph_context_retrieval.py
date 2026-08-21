"""Tests for BGE-seeded graph-aware context expansion."""

from pathlib import Path

import pytest

from ncc_grounded_graph_rag.graph.builder import (
    build_ncc_graph,
)
from ncc_grounded_graph_rag.ingestion.ncc_parser import (
    parse_canonical_records,
)
from ncc_grounded_graph_rag.retrieval.graph_context import (
    GraphContextRetriever,
)
from ncc_grounded_graph_rag.schemas.evidence import (
    EvidenceRecord,
)
from ncc_grounded_graph_rag.schemas.retrieval import (
    RetrievalResult,
    VectorSearchResponse,
)

_SAMPLE_XML = """
<ncc-volume id="volume-1" title="Test Volume">
  <ncc-section id="section-1">
    <sptc>A</sptc>
    <title>Test section</title>

    <clause id="clause-a">
      <sptc>A1G1</sptc>
      <title>Primary clause</title>

      <subclause id="subclause-a1">
        <sptc>A1G1</sptc>

        <content>
          <p>
            Primary evidence references
            <a href="#clause-b">secondary evidence</a>.
          </p>
        </content>
      </subclause>

      <subclause id="subclause-a2">
        <sptc>A1G1</sptc>

        <content>
          <p>Sibling evidence.</p>
        </content>
      </subclause>
    </clause>

    
    <clause id="clause-b">
    <sptc>A1G2</sptc>
    <title>Secondary clause</title>

    <subclause id="subclause-b1">
        <sptc>A1G2</sptc>

        <content>
        <p>Secondary seed evidence.</p>
        </content>
    </subclause>

    <subclause id="subclause-b2">
        <sptc>A1G2</sptc>

        <content>
        <p>Secondary sibling evidence.</p>
        </content>
    </subclause>
    </clause>

    
    <clause id="clause-c">
      <sptc>A1G3</sptc>
      <title>Unrelated clause</title>

      <content>
        <p>Unrelated evidence.</p>
      </content>
    </clause>
  </ncc-section>
</ncc-volume>
""".strip()


class StubVectorRetriever:
    """Deterministic vector backend for graph-context tests."""

    def __init__(
        self,
        results: list[RetrievalResult],
    ) -> None:
        """Store fixed vector retrieval results."""
        self._results = results
        self.requested_top_k: int | None = None

    def search(
        self,
        query: str,
        top_k: int = 10,
    ) -> VectorSearchResponse:
        """Return deterministic vector results."""
        self.requested_top_k = top_k

        selected = self._results[:top_k]

        return VectorSearchResponse(
            query=query,
            model_name="fake-vector-model",
            top_k=top_k,
            result_count=len(selected),
            results=selected,
        )


def load_fixture(
    tmp_path: Path,
) -> tuple[
    list[EvidenceRecord],
    dict[str, EvidenceRecord],
]:
    """Parse reusable test evidence."""
    xml_path = tmp_path / "contents.xml"

    xml_path.write_text(
        _SAMPLE_XML,
        encoding="utf-8",
    )

    records = parse_canonical_records(xml_path)

    records_by_id = {record.record_id: record for record in records}

    return records, records_by_id


def make_result(
    record: EvidenceRecord,
    rank: int,
    score: float,
) -> RetrievalResult:
    """Convert one canonical record to a vector result."""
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
        matched_terms=[],
    )


def test_vector_seed_is_preserved_first(
    tmp_path: Path,
) -> None:
    """The original vector seed should remain first."""
    records, records_by_id = load_fixture(tmp_path)

    graph, _ = build_ncc_graph(records)

    vector = StubVectorRetriever(
        [
            make_result(
                records_by_id["subclause-a1"],
                rank=1,
                score=0.9,
            )
        ]
    )

    retriever = GraphContextRetriever(
        records=records,
        graph=graph,
        vector_retriever=vector,
        seed_k=1,
        context_limit=10,
    )

    response = retriever.search("primary")

    assert response.evidence[0].record_id == "subclause-a1"

    assert response.evidence[0].origins[0].source == "vector_seed"


def test_parent_and_sibling_are_expanded(
    tmp_path: Path,
) -> None:
    """Hierarchy expansion should recover nearby evidence."""
    records, records_by_id = load_fixture(tmp_path)

    graph, _ = build_ncc_graph(records)

    vector = StubVectorRetriever(
        [
            make_result(
                records_by_id["subclause-a1"],
                rank=1,
                score=0.9,
            )
        ]
    )

    retriever = GraphContextRetriever(
        records=records,
        graph=graph,
        vector_retriever=vector,
        seed_k=1,
        context_limit=10,
    )

    response = retriever.search("primary")

    evidence_by_id = {evidence.record_id: evidence for evidence in response.evidence}

    assert "clause-a" in evidence_by_id
    assert "subclause-a2" in evidence_by_id

    parent_sources = {origin.source for origin in (evidence_by_id["clause-a"].origins)}

    sibling_sources = {origin.source for origin in (evidence_by_id["subclause-a2"].origins)}

    assert "parent" in parent_sources
    assert "sibling" in sibling_sources


def test_outgoing_reference_is_expanded(
    tmp_path: Path,
) -> None:
    """Direct canonical references should enter context."""
    records, records_by_id = load_fixture(tmp_path)

    graph, _ = build_ncc_graph(records)

    vector = StubVectorRetriever(
        [
            make_result(
                records_by_id["subclause-a1"],
                rank=1,
                score=0.9,
            )
        ]
    )

    retriever = GraphContextRetriever(
        records=records,
        graph=graph,
        vector_retriever=vector,
        seed_k=1,
        context_limit=10,
    )

    response = retriever.search("primary")

    evidence_by_id = {evidence.record_id: evidence for evidence in response.evidence}

    assert "clause-b" in evidence_by_id

    reference_sources = {origin.source for origin in (evidence_by_id["clause-b"].origins)}

    assert "reference" in reference_sources


def test_structural_nodes_are_not_returned(
    tmp_path: Path,
) -> None:
    """Structural traversal nodes must not become answer context."""
    records, records_by_id = load_fixture(tmp_path)

    graph, _ = build_ncc_graph(records)

    vector = StubVectorRetriever(
        [
            make_result(
                records_by_id["clause-a"],
                rank=1,
                score=0.9,
            )
        ]
    )

    retriever = GraphContextRetriever(
        records=records,
        graph=graph,
        vector_retriever=vector,
        seed_k=1,
        context_limit=10,
    )

    response = retriever.search("primary")

    returned_ids = {evidence.record_id for evidence in response.evidence}

    assert "section-1" not in returned_ids
    assert "volume-1" not in returned_ids


def test_context_limit_is_enforced(
    tmp_path: Path,
) -> None:
    """Graph expansion must remain bounded."""
    records, records_by_id = load_fixture(tmp_path)

    graph, _ = build_ncc_graph(records)

    vector = StubVectorRetriever(
        [
            make_result(
                records_by_id["subclause-a1"],
                rank=1,
                score=0.9,
            )
        ]
    )

    retriever = GraphContextRetriever(
        records=records,
        graph=graph,
        vector_retriever=vector,
        seed_k=1,
        context_limit=2,
    )

    response = retriever.search("primary")

    assert response.context_count == 2
    assert len(response.evidence) == 2

    assert response.evidence[0].record_id == "subclause-a1"


def test_invalid_graph_context_settings_are_rejected(
    tmp_path: Path,
) -> None:
    """Invalid seed and context limits should fail clearly."""
    records, records_by_id = load_fixture(tmp_path)

    graph, _ = build_ncc_graph(records)

    vector = StubVectorRetriever(
        [
            make_result(
                records_by_id["subclause-a1"],
                rank=1,
                score=0.9,
            )
        ]
    )

    with pytest.raises(
        ValueError,
        match="seed_k",
    ):
        GraphContextRetriever(
            records=records,
            graph=graph,
            vector_retriever=vector,
            seed_k=0,
        )

    with pytest.raises(
        ValueError,
        match="context_limit",
    ):
        GraphContextRetriever(
            records=records,
            graph=graph,
            vector_retriever=vector,
            seed_k=5,
            context_limit=4,
        )


def test_all_vector_seeds_precede_graph_expansion(
    tmp_path: Path,
) -> None:
    """Every BGE seed should be retained before expanded context."""
    records, records_by_id = load_fixture(tmp_path)

    graph, _ = build_ncc_graph(records)

    vector = StubVectorRetriever(
        [
            make_result(
                records_by_id["subclause-a1"],
                rank=1,
                score=0.9,
            ),
            make_result(
                records_by_id["subclause-b1"],
                rank=2,
                score=0.8,
            ),
            make_result(
                records_by_id["clause-c"],
                rank=3,
                score=0.7,
            ),
        ]
    )

    retriever = GraphContextRetriever(
        records=records,
        graph=graph,
        vector_retriever=vector,
        seed_k=3,
        context_limit=3,
    )

    response = retriever.search("test query")

    assert [evidence.record_id for evidence in response.evidence] == [
        "subclause-a1",
        "subclause-b1",
        "clause-c",
    ]


def test_graph_expansion_is_round_robin_across_seeds(
    tmp_path: Path,
) -> None:
    """One seed must not monopolize the context budget."""
    records, records_by_id = load_fixture(tmp_path)

    graph, _ = build_ncc_graph(records)

    vector = StubVectorRetriever(
        [
            make_result(
                records_by_id["subclause-a1"],
                rank=1,
                score=0.9,
            ),
            make_result(
                records_by_id["subclause-b1"],
                rank=2,
                score=0.8,
            ),
        ]
    )

    retriever = GraphContextRetriever(
        records=records,
        graph=graph,
        vector_retriever=vector,
        seed_k=2,
        context_limit=6,
    )

    response = retriever.search("test query")

    returned_ids = [evidence.record_id for evidence in response.evidence]

    assert returned_ids == [
        "subclause-a1",
        "subclause-b1",
        "clause-a",
        "clause-b",
        "subclause-a2",
        "subclause-b2",
    ]
