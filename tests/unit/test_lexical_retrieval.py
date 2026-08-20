"""Tests for deterministic BM25 lexical retrieval."""

from pathlib import Path

import pytest

from ncc_grounded_graph_rag.ingestion.ncc_parser import (
    parse_canonical_records,
)
from ncc_grounded_graph_rag.retrieval.lexical import (
    BM25LexicalRetriever,
    tokenize,
)

_SAMPLE_XML = """
<ncc-volume id="volume-1" title="Test Volume">
  <ncc-section id="section-1">
    <sptc>A</sptc>
    <title>General provisions</title>

    <clause id="clause-fire">
      <sptc>A1G1</sptc>
      <title>Fire resistance</title>

      <content>
        <p>
          Fire resistant construction must maintain
          structural stability.
        </p>
      </content>
    </clause>

    <clause id="clause-sprinkler">
      <sptc>A1G2</sptc>
      <title>Automatic sprinkler systems</title>

      <content>
        <p>
          Automatic sprinkler protection must be
          provided where required.
        </p>
      </content>
    </clause>

    <clause id="clause-title-only">
      <sptc>A1G3</sptc>
      <title>Smoke detection</title>
    </clause>

    <clause id="clause-tie-one">
      <sptc>A1G4</sptc>

      <content>
        <p>Unique tieword.</p>
      </content>
    </clause>

    <clause id="clause-tie-two">
      <sptc>A1G5</sptc>

      <content>
        <p>Unique tieword.</p>
      </content>
    </clause>

    <table-reference
        id="table-reference-1"
        sptc="A1T1"
    >
      <title>Classification table</title>

      <table id="table-1">
        <tbody>
          <tr>
            <td>Class 9b</td>
            <td>Assembly building</td>
          </tr>
        </tbody>
      </table>
    </table-reference>
  </ncc-section>
</ncc-volume>
""".strip()


def build_retriever(
    tmp_path: Path,
) -> BM25LexicalRetriever:
    """Build the reusable lexical test index."""
    xml_path = tmp_path / "contents.xml"

    xml_path.write_text(
        _SAMPLE_XML,
        encoding="utf-8",
    )

    records = parse_canonical_records(xml_path)

    return BM25LexicalRetriever(records)


def test_tokenization_is_normalized() -> None:
    """Tokenization should be case-insensitive and deterministic."""
    assert tokenize("Fire-resistance: Class 9B!") == [
        "fire",
        "resistance",
        "class",
        "9b",
    ]


def test_unique_term_ranks_expected_record_first(
    tmp_path: Path,
) -> None:
    """A distinctive evidence term should retrieve its record."""
    retriever = build_retriever(tmp_path)

    response = retriever.search(
        "sprinkler",
        top_k=3,
    )

    assert response.result_count >= 1

    assert response.results[0].record_id == "clause-sprinkler"

    assert "sprinkler" in response.results[0].matched_terms


def test_title_is_searchable_without_body_text(
    tmp_path: Path,
) -> None:
    """Record titles should participate in lexical retrieval."""
    retriever = build_retriever(tmp_path)

    response = retriever.search("smoke detection")

    assert response.results[0].record_id == "clause-title-only"


def test_table_cells_are_searchable(
    tmp_path: Path,
) -> None:
    """Structured table content should participate in search."""
    retriever = build_retriever(tmp_path)

    response = retriever.search("assembly building")

    assert response.results[0].record_id == "table-reference-1"


def test_equal_scores_use_source_order_as_tiebreaker(
    tmp_path: Path,
) -> None:
    """Equivalent BM25 results should have stable ordering."""
    retriever = build_retriever(tmp_path)

    response = retriever.search(
        "tieword",
        top_k=2,
    )

    assert [result.record_id for result in response.results] == [
        "clause-tie-one",
        "clause-tie-two",
    ]


def test_empty_and_invalid_queries_are_handled(
    tmp_path: Path,
) -> None:
    """Empty queries should return no results."""
    retriever = build_retriever(tmp_path)

    response = retriever.search("!!!")

    assert response.normalized_query_terms == []

    assert response.results == []

    with pytest.raises(
        ValueError,
        match="top_k",
    ):
        retriever.search(
            "fire",
            top_k=0,
        )
