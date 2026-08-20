"""Validate canonical NCC evidence records before graph construction."""

from collections import Counter
from pathlib import Path
from typing import Any

from ncc_grounded_graph_rag.ingestion.ncc_parser import (
    parse_ncc_xml,
)
from ncc_grounded_graph_rag.ingestion.xml_inspector import (
    local_name,
)
from ncc_grounded_graph_rag.schemas.evidence import (
    EvidenceRecord,
    EvidenceType,
)
from ncc_grounded_graph_rag.schemas.record_integrity import (
    CanonicalRecordIntegrityReport,
    LinkResolutionReport,
    ReferenceResolutionReport,
)

_TABLE_RECORD_TYPES = {
    EvidenceType.TABLE_REFERENCE,
    EvidenceType.TABLE_REFERENCE_VARIATION,
    EvidenceType.TABLE_VARIATION,
}


def load_canonical_records(
    jsonl_path: Path,
) -> list[EvidenceRecord]:
    """Load and validate canonical evidence records from JSONL."""
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Canonical record file does not exist: {jsonl_path}")

    records: list[EvidenceRecord] = []

    with jsonl_path.open(
        "r",
        encoding="utf-8",
    ) as input_file:
        for line_number, line in enumerate(
            input_file,
            start=1,
        ):
            if not line.strip():
                continue

            try:
                record = EvidenceRecord.model_validate_json(line)
            except ValueError as exc:
                raise ValueError(f"Invalid canonical record on line {line_number}: {exc}") from exc

            records.append(record)

    return records


def collect_xml_ids(xml_tree: Any) -> set[str]:
    """Collect every XML id value, including non-canonical anchors."""
    root = xml_tree.getroot()

    return {
        value
        for element in root.iter()
        for raw_name, value in element.attrib.items()
        if local_name(raw_name) == "id"
    }


def _duplicate_values(
    values: list[str],
) -> list[str]:
    """Return duplicated string values in deterministic order."""
    counts = Counter(values)

    return sorted(value for value, count in counts.items() if count > 1)


def _duplicate_integer_values(
    values: list[int],
) -> list[int]:
    """Return duplicated integer values in deterministic order."""
    counts = Counter(values)

    return sorted(value for value, count in counts.items() if count > 1)


def _expected_citation_record_ids(
    record: EvidenceRecord,
    records_by_id: dict[str, EvidenceRecord],
) -> tuple[list[str], bool]:
    """Return the expected parent chain and whether a cycle exists."""
    reversed_ids: list[str] = []
    visited: set[str] = set()

    current: EvidenceRecord | None = record

    while current is not None:
        if current.record_id in visited:
            return [], True

        visited.add(current.record_id)
        reversed_ids.append(current.record_id)

        if current.parent_record_id is None:
            break

        current = records_by_id.get(current.parent_record_id)

        if current is None:
            break

    return list(reversed(reversed_ids)), False


def _validate_href_resolution(
    records: list[EvidenceRecord],
    xml_ids: set[str],
    canonical_source_ids: set[str],
) -> LinkResolutionReport:
    """Classify canonical-record href values by target resolution."""
    stored_href_values = 0
    internal_href_values = 0
    external_href_values = 0

    canonical_targets: list[str] = []
    xml_only_targets: list[str] = []
    unresolved_targets: list[str] = []

    for record in records:
        for href in record.hrefs:
            stored_href_values += 1

            if not href.startswith("#"):
                external_href_values += 1
                continue

            internal_href_values += 1
            target = href.removeprefix("#")

            if target in canonical_source_ids:
                canonical_targets.append(target)
            elif target in xml_ids:
                xml_only_targets.append(target)
            else:
                unresolved_targets.append(target)

    unique_canonical_targets = set(canonical_targets)
    unique_xml_only_targets = set(xml_only_targets)
    unique_unresolved_targets = set(unresolved_targets)

    return LinkResolutionReport(
        stored_href_values=stored_href_values,
        internal_href_values=internal_href_values,
        external_href_values=external_href_values,
        canonical_target_values=len(canonical_targets),
        xml_only_target_values=len(xml_only_targets),
        unresolved_source_target_values=len(unresolved_targets),
        unique_canonical_targets=len(unique_canonical_targets),
        unique_xml_only_targets=len(unique_xml_only_targets),
        unique_unresolved_source_targets=len(unique_unresolved_targets),
        xml_only_targets=sorted(unique_xml_only_targets),
        unresolved_source_targets=sorted(unique_unresolved_targets),
    )


def _validate_reference_resolution(
    records: list[EvidenceRecord],
    xml_ids: set[str],
    canonical_source_ids: set[str],
) -> ReferenceResolutionReport:
    """Classify explicit reference values by target resolution."""
    canonical_targets: list[str] = []
    xml_only_targets: list[str] = []
    unresolved_targets: list[str] = []

    stored_reference_values = 0

    for record in records:
        for reference in record.references:
            stored_reference_values += 1

            if reference in canonical_source_ids:
                canonical_targets.append(reference)
            elif reference in xml_ids:
                xml_only_targets.append(reference)
            else:
                unresolved_targets.append(reference)

    unique_canonical_targets = set(canonical_targets)
    unique_xml_only_targets = set(xml_only_targets)
    unique_unresolved_targets = set(unresolved_targets)

    return ReferenceResolutionReport(
        stored_reference_values=stored_reference_values,
        canonical_target_values=len(canonical_targets),
        xml_only_target_values=len(xml_only_targets),
        unresolved_source_target_values=len(unresolved_targets),
        unique_canonical_targets=len(unique_canonical_targets),
        unique_xml_only_targets=len(unique_xml_only_targets),
        unique_unresolved_source_targets=len(unique_unresolved_targets),
        xml_only_targets=sorted(unique_xml_only_targets),
        unresolved_source_targets=sorted(unique_unresolved_targets),
    )


def asset_path_exists(
    corpus_root: Path,
    asset_path: str,
) -> bool:
    """Check whether an NCC asset reference resolves locally."""
    referenced_path = Path(asset_path)

    candidate_paths = (
        corpus_root / referenced_path,
        corpus_root / "images" / referenced_path.name,
    )

    return any(candidate_path.is_file() for candidate_path in candidate_paths)


def validate_canonical_records(
    records: list[EvidenceRecord],
    xml_path: Path,
    canonical_records_path: Path | None = None,
) -> CanonicalRecordIntegrityReport:
    """Validate canonical records against hierarchy and source XML."""
    xml_tree = parse_ncc_xml(xml_path)
    xml_ids = collect_xml_ids(xml_tree)

    record_ids = [record.record_id for record in records]

    source_ids = [record.source_id for record in records if record.source_id is not None]

    source_orders = [record.source_order for record in records]

    source_xpaths = [record.source_xpath for record in records]

    duplicate_record_ids = _duplicate_values(record_ids)

    duplicate_source_ids = _duplicate_values(source_ids)

    duplicate_source_orders = _duplicate_integer_values(source_orders)

    duplicate_source_xpaths = _duplicate_values(source_xpaths)

    records_by_id = {record.record_id: record for record in records}

    canonical_source_ids = set(source_ids)

    expected_source_orders = list(range(len(records)))

    source_order_is_contiguous = source_orders == expected_source_orders

    unresolved_parent_record_ids: dict[str, str] = {}

    for record in records:
        parent_id = record.parent_record_id

        if parent_id is not None and parent_id not in records_by_id:
            unresolved_parent_record_ids[record.record_id] = parent_id

    citation_path_mismatches: list[str] = []
    citation_render_mismatches: list[str] = []
    parent_cycle_record_ids: list[str] = []

    for record in records:
        expected_ids, has_cycle = _expected_citation_record_ids(
            record,
            records_by_id,
        )

        if has_cycle:
            parent_cycle_record_ids.append(record.record_id)
            continue

        actual_ids = [segment.record_id for segment in record.citation_path]

        if actual_ids != expected_ids:
            citation_path_mismatches.append(record.record_id)

        expected_citation = " > ".join(
            segment.label for segment in record.citation_path if segment.label
        )

        if record.citation != expected_citation:
            citation_render_mismatches.append(record.record_id)

    table_rows_on_non_table_record_ids = sorted(
        record.record_id
        for record in records
        if (record.table_rows and record.record_type not in _TABLE_RECORD_TYPES)
    )

    corpus_root = xml_path.parent

    missing_asset_paths = sorted(
        {
            asset_path
            for record in records
            for asset_path in record.asset_paths
            if not asset_path_exists(
                corpus_root,
                asset_path,
            )
        }
    )

    empty_text_counts = Counter(record.record_type.value for record in records if not record.text)

    empty_text_records_by_type = {
        record_type: empty_text_counts[record_type] for record_type in sorted(empty_text_counts)
    }

    href_resolution = _validate_href_resolution(
        records=records,
        xml_ids=xml_ids,
        canonical_source_ids=canonical_source_ids,
    )

    reference_resolution = _validate_reference_resolution(
        records=records,
        xml_ids=xml_ids,
        canonical_source_ids=canonical_source_ids,
    )

    hard_failure_present = any(
        (
            duplicate_record_ids,
            duplicate_source_ids,
            not source_order_is_contiguous,
            duplicate_source_orders,
            duplicate_source_xpaths,
            unresolved_parent_record_ids,
            parent_cycle_record_ids,
            citation_path_mismatches,
            citation_render_mismatches,
            table_rows_on_non_table_record_ids,
            missing_asset_paths,
            reference_resolution.unresolved_source_targets,
        )
    )

    return CanonicalRecordIntegrityReport(
        source_xml_path=str(xml_path.resolve()),
        canonical_records_path=(
            str(canonical_records_path.resolve()) if canonical_records_path is not None else None
        ),
        record_count=len(records),
        unique_record_ids=len(set(record_ids)),
        generated_identifier_count=sum(record.source_id is None for record in records),
        duplicate_record_ids=duplicate_record_ids,
        duplicate_source_ids=duplicate_source_ids,
        source_order_is_contiguous=(source_order_is_contiguous),
        duplicate_source_orders=duplicate_source_orders,
        duplicate_source_xpaths=duplicate_source_xpaths,
        unresolved_parent_record_ids=(unresolved_parent_record_ids),
        parent_cycle_record_ids=sorted(parent_cycle_record_ids),
        citation_path_mismatch_record_ids=sorted(citation_path_mismatches),
        citation_render_mismatch_record_ids=sorted(citation_render_mismatches),
        table_rows_on_non_table_record_ids=(table_rows_on_non_table_record_ids),
        missing_asset_paths=missing_asset_paths,
        empty_text_records_by_type=(empty_text_records_by_type),
        href_resolution=href_resolution,
        reference_resolution=reference_resolution,
        integrity_passed=not hard_failure_present,
    )
