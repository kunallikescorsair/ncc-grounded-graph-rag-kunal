"""Retrieval scope policy for canonical NCC evidence."""

from collections.abc import Sequence

from ncc_grounded_graph_rag.schemas.evidence import (
    EvidenceRecord,
    EvidenceType,
)

ANSWER_BEARING_EVIDENCE_TYPES: frozenset[EvidenceType] = frozenset(
    {
        EvidenceType.CLAUSE,
        EvidenceType.SUBCLAUSE,
        EvidenceType.CLAUSE_VARIATION,
        EvidenceType.SUBCLAUSE_VARIATION,
        EvidenceType.GLOSSARY_ENTRY,
        EvidenceType.GLOSSARY_ENTRY_VARIATION,
        EvidenceType.TABLE_REFERENCE,
        EvidenceType.TABLE_REFERENCE_VARIATION,
        EvidenceType.TABLE_VARIATION,
        EvidenceType.CALLOUT,
    }
)


def is_answer_bearing_type(
    record_type: EvidenceType,
) -> bool:
    """Return whether an evidence type participates in text retrieval."""
    return record_type in ANSWER_BEARING_EVIDENCE_TYPES


def select_answer_bearing_records(
    records: Sequence[EvidenceRecord],
) -> list[EvidenceRecord]:
    """Select retrieval-eligible NCC records while preserving order."""
    return [record for record in records if is_answer_bearing_type(record.record_type)]
