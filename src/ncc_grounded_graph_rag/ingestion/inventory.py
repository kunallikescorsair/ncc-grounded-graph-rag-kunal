"""Build a deterministic inventory of NCC corpus files."""

import hashlib
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

from ncc_grounded_graph_rag.schemas.inventory import (
    DataFileRecord,
    DataInventory,
    FileCategory,
)

_HASH_CHUNK_SIZE = 1024 * 1024


def calculate_sha256(file_path: Path) -> str:
    """Calculate the SHA-256 checksum of a file using streamed reads."""
    digest = hashlib.sha256()

    with file_path.open("rb") as file_handle:
        while chunk := file_handle.read(_HASH_CHUNK_SIZE):
            digest.update(chunk)

    return digest.hexdigest()


def classify_file(file_path: Path, root_path: Path) -> FileCategory:
    """Classify a corpus file using its location and extension."""
    relative_path = file_path.relative_to(root_path)
    directory_parts = set(relative_path.parts[:-1])
    suffix = file_path.suffix.lower()

    if suffix == ".xml":
        return FileCategory.XML

    if suffix == ".xsd" or "schema" in directory_parts:
        return FileCategory.XSD

    if suffix == ".svg" or "images" in directory_parts:
        return FileCategory.SVG

    if suffix in {".jsonl", ".gexf"} or "graph" in directory_parts:
        return FileCategory.GRAPH

    if "guide" in directory_parts:
        return FileCategory.GUIDE

    if "supplied_code" in directory_parts:
        return FileCategory.SUPPLIED_CODE

    return FileCategory.OTHER


def iter_inventory_files(root_path: Path) -> Iterator[Path]:
    """Yield regular non-hidden files in deterministic order."""
    files = (
        path for path in root_path.rglob("*") if path.is_file() and not path.name.startswith(".")
    )

    yield from sorted(files, key=lambda path: path.as_posix())


def build_data_inventory(
    root_path: Path,
    *,
    corpus_name: str = "NCC 2025 Volume One",
    dataset_version: str = "v1.2",
) -> DataInventory:
    """Build an inventory for every file below the corpus root."""
    resolved_root = root_path.resolve()

    if not resolved_root.exists():
        raise FileNotFoundError(f"Raw corpus directory does not exist: {resolved_root}")

    if not resolved_root.is_dir():
        raise NotADirectoryError(f"Raw corpus path is not a directory: {resolved_root}")

    records: list[DataFileRecord] = []

    for file_path in iter_inventory_files(resolved_root):
        size_bytes = file_path.stat().st_size

        records.append(
            DataFileRecord(
                relative_path=file_path.relative_to(resolved_root).as_posix(),
                file_name=file_path.name,
                category=classify_file(file_path, resolved_root),
                suffix=file_path.suffix.lower(),
                size_bytes=size_bytes,
                sha256=calculate_sha256(file_path),
            )
        )

    return DataInventory(
        corpus_name=corpus_name,
        dataset_version=dataset_version,
        generated_at=datetime.now(UTC),
        root_path=str(resolved_root),
        file_count=len(records),
        total_size_bytes=sum(record.size_bytes for record in records),
        files=records,
    )


def write_data_inventory(
    inventory: DataInventory,
    output_path: Path,
) -> None:
    """Write an inventory as formatted UTF-8 JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        inventory.model_dump_json(indent=2),
        encoding="utf-8",
    )
