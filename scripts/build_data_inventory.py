"""Generate a deterministic inventory of the NCC public corpus."""

from collections import Counter
from pathlib import Path

from ncc_grounded_graph_rag.ingestion.inventory import (
    build_data_inventory,
    write_data_inventory,
)


def main() -> None:
    """Build, save and summarise the raw corpus inventory."""
    project_root = Path(__file__).resolve().parents[1]

    raw_corpus_path = project_root / "data" / "raw" / "ncc-2025-volume-one-v1.2"

    output_path = project_root / "artifacts" / "reports" / "data_inventory.json"

    inventory = build_data_inventory(raw_corpus_path)
    write_data_inventory(inventory, output_path)

    category_counts = Counter(record.category.value for record in inventory.files)

    print(f"Corpus: {inventory.corpus_name}")
    print(f"Dataset version: {inventory.dataset_version}")
    print(f"Files: {inventory.file_count}")
    print(f"Total bytes: {inventory.total_size_bytes:,}")
    print("Categories:")

    for category, count in sorted(category_counts.items()):
        print(f"  {category}: {count}")

    print(f"Inventory saved to: {output_path}")


if __name__ == "__main__":
    main()
