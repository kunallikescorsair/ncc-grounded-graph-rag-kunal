"""Tests for persisted vector retrieval."""

from pathlib import Path

import numpy as np
import pytest

from ncc_grounded_graph_rag.ingestion.ncc_parser import (
    parse_canonical_records,
)
from ncc_grounded_graph_rag.retrieval.vector import (
    EmbeddingEncoder,
    FloatArray,
    VectorRetriever,
    build_vector_index,
    load_vector_index,
    save_vector_index,
)
from ncc_grounded_graph_rag.schemas.evidence import (
    EvidenceRecord,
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

    <clause id="clause-accessible">
      <sptc>A1G3</sptc>
      <title>Accessible sanitary facilities</title>

      <content>
        <p>
          Accessible sanitary facilities must be
          provided where required.
        </p>
      </content>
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
  </ncc-section>
</ncc-volume>
""".strip()


class FakeEncoder:
    """Small deterministic encoder used without model downloads."""

    @property
    def model_name(self) -> str:
        """Return deterministic fake model identifier."""
        return "fake-test-encoder"

    @property
    def query_prefix(self) -> str:
        """Return deterministic fake query prefix."""
        return "fake-query: "

    @staticmethod
    def _vector(
        text: str,
    ) -> FloatArray:
        """Convert known test concepts into a small vector."""
        normalized = text.lower()

        return np.asarray(
            [
                float("fire" in normalized),
                float("sprinkler" in normalized),
                float("accessible" in normalized or "accessibility" in normalized),
                float("tieword" in normalized),
                0.1,
            ],
            dtype=np.float32,
        )

    def encode_documents(
        self,
        texts: list[str],
        batch_size: int = 32,
    ) -> FloatArray:
        """Encode deterministic fake document vectors."""
        _ = batch_size

        return np.asarray(
            [self._vector(text) for text in texts],
            dtype=np.float32,
        )

    def encode_query(
        self,
        query: str,
    ) -> FloatArray:
        """Encode one deterministic fake query."""
        return self._vector(query)


class DifferentFakeEncoder(FakeEncoder):
    """Fake encoder representing a different model."""

    @property
    def model_name(self) -> str:
        """Return a deliberately mismatched model name."""
        return "different-fake-encoder"


def build_fixture(
    tmp_path: Path,
) -> tuple[
    list[EvidenceRecord],
    EmbeddingEncoder,
]:
    """Build canonical records and fake encoder."""
    xml_path = tmp_path / "contents.xml"

    xml_path.write_text(
        _SAMPLE_XML,
        encoding="utf-8",
    )

    records = parse_canonical_records(xml_path)

    encoder: EmbeddingEncoder = FakeEncoder()

    return records, encoder


def test_vector_index_has_one_row_per_record(
    tmp_path: Path,
) -> None:
    """Every canonical record should receive one embedding."""
    records, encoder = build_fixture(tmp_path)

    index = build_vector_index(
        records=records,
        encoder=encoder,
    )

    assert index.record_count == len(records)

    assert index.embeddings.shape[0] == len(records)

    assert index.embedding_dimension == 5


def test_vector_index_round_trip(
    tmp_path: Path,
) -> None:
    """Persisted indexes should load without changing vectors."""
    records, encoder = build_fixture(tmp_path)

    index = build_vector_index(
        records=records,
        encoder=encoder,
    )

    index_path = tmp_path / "vector_index.npz"

    save_vector_index(
        index=index,
        output_path=index_path,
    )

    loaded = load_vector_index(index_path)

    assert loaded.record_ids == index.record_ids

    assert loaded.model_name == index.model_name

    assert loaded.query_prefix == index.query_prefix

    np.testing.assert_allclose(
        loaded.embeddings,
        index.embeddings,
    )


def test_vector_search_ranks_expected_record_first(
    tmp_path: Path,
) -> None:
    """Vector similarity should rank the matching concept first."""
    records, encoder = build_fixture(tmp_path)

    index = build_vector_index(
        records=records,
        encoder=encoder,
    )

    retriever = VectorRetriever(
        records=records,
        index=index,
        encoder=encoder,
    )

    response = retriever.search(
        "sprinkler protection",
        top_k=3,
    )

    assert response.results[0].record_id == "clause-sprinkler"

    assert response.results[0].score > response.results[1].score


def test_equal_scores_use_source_order(
    tmp_path: Path,
) -> None:
    """Equal vector scores should use deterministic source order."""
    records, encoder = build_fixture(tmp_path)

    index = build_vector_index(
        records=records,
        encoder=encoder,
    )

    retriever = VectorRetriever(
        records=records,
        index=index,
        encoder=encoder,
    )

    response = retriever.search(
        "tieword",
        top_k=2,
    )

    assert [result.record_id for result in response.results] == [
        "clause-tie-one",
        "clause-tie-two",
    ]


def test_mismatched_encoder_is_rejected(
    tmp_path: Path,
) -> None:
    """A query encoder must match the persisted index model."""
    records, encoder = build_fixture(tmp_path)

    index = build_vector_index(
        records=records,
        encoder=encoder,
    )

    with pytest.raises(
        ValueError,
        match="model",
    ):
        VectorRetriever(
            records=records,
            index=index,
            encoder=DifferentFakeEncoder(),
        )


def test_empty_query_and_invalid_top_k(
    tmp_path: Path,
) -> None:
    """Empty queries should be safe and invalid top-k rejected."""
    records, encoder = build_fixture(tmp_path)

    index = build_vector_index(
        records=records,
        encoder=encoder,
    )

    retriever = VectorRetriever(
        records=records,
        index=index,
        encoder=encoder,
    )

    response = retriever.search("   ")

    assert response.results == []

    with pytest.raises(
        ValueError,
        match="top_k",
    ):
        retriever.search(
            "fire",
            top_k=0,
        )
