"""Tests for deterministic raw corpus inventory generation."""

import hashlib
from pathlib import Path

import pytest

from ncc_grounded_graph_rag.ingestion.inventory import (
    build_data_inventory,
    calculate_sha256,
    classify_file,
)
from ncc_grounded_graph_rag.schemas.inventory import FileCategory


def test_calculate_sha256(tmp_path: Path) -> None:
    """Checksum generation should match hashlib."""
    file_path = tmp_path / "sample.txt"
    content = b"NCC inventory test"

    file_path.write_bytes(content)

    expected = hashlib.sha256(content).hexdigest()

    assert calculate_sha256(file_path) == expected


@pytest.mark.parametrize(
    ("relative_path", "expected_category"),
    [
        ("contents.xml", FileCategory.XML),
        ("schema/ncc.xsd", FileCategory.XSD),
        ("images/example.svg", FileCategory.SVG),
        ("graph/nodes.jsonl", FileCategory.GRAPH),
        ("guide/project-guide.pdf", FileCategory.GUIDE),
        ("supplied_code/build_graph.py", FileCategory.SUPPLIED_CODE),
        ("notes.txt", FileCategory.OTHER),
    ],
)
def test_classify_file(
    tmp_path: Path,
    relative_path: str,
    expected_category: FileCategory,
) -> None:
    """Files should be assigned to the expected category."""
    root_path = tmp_path / "corpus"
    file_path = root_path / relative_path

    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text("test", encoding="utf-8")

    assert classify_file(file_path, root_path) == expected_category


def test_build_data_inventory(tmp_path: Path) -> None:
    """Inventory should classify, count and order corpus files."""
    raw_root = tmp_path / "ncc"
    schema_directory = raw_root / "schema"
    images_directory = raw_root / "images"

    schema_directory.mkdir(parents=True)
    images_directory.mkdir(parents=True)

    (raw_root / "contents.xml").write_text(
        "<ncc />",
        encoding="utf-8",
    )
    (schema_directory / "ncc.xsd").write_text(
        "<schema />",
        encoding="utf-8",
    )
    (images_directory / "example.svg").write_text(
        "<svg />",
        encoding="utf-8",
    )
    (raw_root / ".DS_Store").write_bytes(b"hidden")

    inventory = build_data_inventory(raw_root)

    assert inventory.file_count == 3
    assert inventory.total_size_bytes > 0

    relative_paths = [record.relative_path for record in inventory.files]

    assert relative_paths == sorted(relative_paths)
    assert ".DS_Store" not in relative_paths

    category_counts = {
        category: sum(record.category == category for record in inventory.files)
        for category in FileCategory
    }

    assert category_counts[FileCategory.XML] == 1
    assert category_counts[FileCategory.XSD] == 1
    assert category_counts[FileCategory.SVG] == 1


def test_missing_inventory_root_raises_error(tmp_path: Path) -> None:
    """A missing corpus directory should produce a clear error."""
    missing_path = tmp_path / "missing"

    with pytest.raises(FileNotFoundError):
        build_data_inventory(missing_path)
