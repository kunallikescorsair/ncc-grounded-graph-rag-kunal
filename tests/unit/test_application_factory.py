"""Tests for production NCC QA service construction."""

from pathlib import Path

import pytest

from ncc_grounded_graph_rag.application.factory import (
    DEFAULT_CANONICAL_RECORDS_PATH,
    build_local_qa_service,
)


def test_factory_rejects_missing_canonical_records(
    tmp_path: Path,
) -> None:
    """Production service requires canonical NCC records."""
    with pytest.raises(
        FileNotFoundError,
        match="Canonical NCC records",
    ):
        build_local_qa_service(project_root=tmp_path)


def test_factory_rejects_missing_vector_index(
    tmp_path: Path,
) -> None:
    """Production service requires the persisted BGE index."""
    canonical_path = tmp_path / DEFAULT_CANONICAL_RECORDS_PATH

    canonical_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    canonical_path.write_text(
        "",
        encoding="utf-8",
    )

    with pytest.raises(
        FileNotFoundError,
        match="BGE vector index",
    ):
        build_local_qa_service(project_root=tmp_path)
