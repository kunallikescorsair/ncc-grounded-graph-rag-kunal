# Data

This directory contains source metadata and local generated data used by the
Grounded Graph-RAG Assistant for NCC 2025.

## Source corpus

Development used:

    NCC 2025 Volume One
    Version: v1.2

The source metadata is recorded in:

    data/sources/ncc-2025-volume-one-v1.2.yaml

The local source bundle is expected at:

    data/raw/ncc-2025-volume-one-v1.2/

and contains:

    contents.xml
    images/
    schema/

## Repository policy

Raw NCC source files are not committed to Git.

Generated intermediate and processed files are also excluded from Git:

    data/raw/
    data/interim/
    data/processed/

Only `.gitkeep` placeholders and source metadata are tracked.

This keeps externally sourced NCC material and generated artifacts separate
from the project's original source code.

## Generated canonical corpus

The deterministic ingestion pipeline produces:

    data/processed/canonical_records.jsonl

The development corpus contained:

    5,520 canonical evidence records

The answer-bearing retrieval subset contained:

    4,942 records

## Rebuilding

After obtaining the required NCC source bundle locally:

    uv run python scripts/build_data_inventory.py
    uv run python scripts/inspect_xml_structure.py
    uv run python scripts/build_canonical_records.py
    uv run python scripts/validate_canonical_records.py
    uv run python scripts/build_graph.py
    uv run python scripts/validate_graph.py
    uv run python scripts/build_vector_index.py

The production application expects at least:

    data/processed/canonical_records.jsonl
    artifacts/indexes/ncc_bge_small_en_v1_5.npz

## Rights and attribution

NCC material is external content published by the Australian Building Codes
Board on behalf of Australian governments.

The repository's MIT licence applies to the original software in this project;
it does not relicense NCC content or other third-party material.

See:

    THIRD_PARTY_NOTICES.md

for attribution and third-party material notes.
