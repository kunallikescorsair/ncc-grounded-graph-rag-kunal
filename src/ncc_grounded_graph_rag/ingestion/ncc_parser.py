"""Convert NCC XML entities into stable canonical evidence records."""

from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from typing import Any

from lxml import etree  # type: ignore[import-untyped]

from ncc_grounded_graph_rag.ingestion.xml_inspector import (
    create_xml_parser,
    local_name,
)
from ncc_grounded_graph_rag.schemas.evidence import (
    CitationSegment,
    EvidenceRecord,
    EvidenceType,
)

_TAG_TO_EVIDENCE_TYPE: dict[str, EvidenceType] = {
    "ncc-volume": EvidenceType.VOLUME,
    "ncc-section": EvidenceType.SECTION,
    "part": EvidenceType.PART,
    "intro-part": EvidenceType.INTRO_PART,
    "schedule-part": EvidenceType.SCHEDULE_PART,
    "specification": EvidenceType.SPECIFICATION,
    "spec-topic": EvidenceType.SPEC_TOPIC,
    "subtopic": EvidenceType.SUBTOPIC,
    "page": EvidenceType.PAGE,
    "ncc-glossary": EvidenceType.GLOSSARY,
    "clause": EvidenceType.CLAUSE,
    "subclause": EvidenceType.SUBCLAUSE,
    "clause-variation": EvidenceType.CLAUSE_VARIATION,
    "subclause-variation": EvidenceType.SUBCLAUSE_VARIATION,
    "glossentry": EvidenceType.GLOSSARY_ENTRY,
    "glossentry-variation": (EvidenceType.GLOSSARY_ENTRY_VARIATION),
    "table-reference": EvidenceType.TABLE_REFERENCE,
    "table-reference-variation": (EvidenceType.TABLE_REFERENCE_VARIATION),
    "table-variation": EvidenceType.TABLE_VARIATION,
    "image-reference": EvidenceType.IMAGE_REFERENCE,
    "image-reference-variation": (EvidenceType.IMAGE_REFERENCE_VARIATION),
    "callout": EvidenceType.CALLOUT,
}

_RECORD_BOUNDARY_TAGS = set(_TAG_TO_EVIDENCE_TYPE)

_EXCLUDED_TEXT_SUBTREES = {
    "meta",
    "resources",
    "related-links",
}

_VARIATION_TYPES = {
    EvidenceType.CLAUSE_VARIATION,
    EvidenceType.SUBCLAUSE_VARIATION,
    EvidenceType.GLOSSARY_ENTRY_VARIATION,
    EvidenceType.TABLE_REFERENCE_VARIATION,
    EvidenceType.TABLE_VARIATION,
    EvidenceType.IMAGE_REFERENCE_VARIATION,
}


def parse_ncc_xml(xml_path: Path) -> Any:
    """Parse the NCC XML document with the project's secure parser."""
    if not xml_path.is_file():
        raise FileNotFoundError(f"NCC XML file does not exist: {xml_path}")

    return etree.parse(
        str(xml_path),
        create_xml_parser(),
    )


def normalise_text_value(value: str | None) -> str | None:
    """Collapse repeated whitespace and return None for empty text."""
    if value is None:
        return None

    normalised = " ".join(value.split())
    return normalised or None


def normalise_element_text(element: Any) -> str:
    """Extract all readable text from one XML element."""
    return " ".join(text.strip() for text in element.itertext() if text.strip())


def direct_child(
    element: Any,
    child_name: str,
) -> Any | None:
    """Return the first direct child with the requested local name."""
    for child in element:
        if local_name(child.tag) == child_name:
            return child

    return None


def direct_child_text(
    element: Any,
    child_name: str,
) -> str | None:
    """Return normalised text from one direct child element."""
    child = direct_child(element, child_name)

    if child is None:
        return None

    return normalise_text_value(normalise_element_text(child))


def structural_value(
    element: Any,
    field_name: str,
) -> str | None:
    """Read a value from a direct child or XML attribute."""
    return direct_child_text(element, field_name) or normalise_text_value(element.get(field_name))


def _collect_owned_text_parts(
    current: Any,
    root: Any,
    output: list[str],
) -> None:
    """Collect text owned by root without entering child records."""
    if current.text and current.text.strip():
        output.append(current.text.strip())

    for child in current:
        child_name = local_name(child.tag)

        should_skip = child_name in _EXCLUDED_TEXT_SUBTREES or (
            child is not root and child_name in _RECORD_BOUNDARY_TAGS
        )

        if not should_skip:
            _collect_owned_text_parts(
                child,
                root,
                output,
            )

        if child.tail and child.tail.strip():
            output.append(child.tail.strip())


def extract_owned_text(element: Any) -> str:
    """Extract text belonging only to the current canonical entity."""
    parts: list[str] = []

    _collect_owned_text_parts(
        element,
        element,
        parts,
    )

    return " ".join(" ".join(parts).split())


def iter_owned_elements(element: Any) -> Iterator[Any]:
    """Yield an element subtree without entering nested records."""
    yield element

    for child in element:
        child_name = local_name(child.tag)

        if child_name in _EXCLUDED_TEXT_SUBTREES:
            continue

        if child_name in _RECORD_BOUNDARY_TAGS:
            continue

        yield from iter_owned_elements(child)


def collect_owned_attribute_values(
    element: Any,
    attribute_name: str,
) -> list[str]:
    """Collect unique attribute values owned by one record."""
    values: list[str] = []

    for owned_element in iter_owned_elements(element):
        for raw_name, value in owned_element.attrib.items():
            if local_name(raw_name) != attribute_name:
                continue

            if value not in values:
                values.append(value)

    return values


def collect_owned_asset_paths(element: Any) -> list[str]:
    """Collect referenced SVG asset paths owned by one record."""
    asset_paths: list[str] = []

    for owned_element in iter_owned_elements(element):
        for value in owned_element.attrib.values():
            if ".svg" not in value.lower():
                continue

            if value not in asset_paths:
                asset_paths.append(value)

    return asset_paths


def extract_table_rows(element: Any) -> list[list[str]]:
    """Extract rows from a table owned by an evidence record."""
    table = next(
        (
            owned_element
            for owned_element in iter_owned_elements(element)
            if (owned_element is not element and local_name(owned_element.tag) == "table")
        ),
        None,
    )

    if table is None:
        return []

    rows: list[list[str]] = []

    for row in table.iter():
        if local_name(row.tag) != "tr":
            continue

        cells = [
            normalise_element_text(cell) for cell in row if local_name(cell.tag) in {"th", "td"}
        ]

        cells = [" ".join(cell.split()) for cell in cells]

        if cells:
            rows.append(cells)

    return rows


def build_record_id(
    xml_tree: Any,
    element: Any,
    record_type: EvidenceType,
) -> str:
    """Build a stable ID from the source ID or deterministic XPath."""
    source_id = element.get("id")

    if source_id:
        return str(source_id)

    xpath = str(xml_tree.getpath(element))
    digest = sha256(xpath.encode("utf-8")).hexdigest()[:20]

    return f"generated:{record_type.value}:{digest}"


def nearest_parent_record_id(
    xml_tree: Any,
    element: Any,
) -> str | None:
    """Find the nearest canonical-record ancestor."""
    current = element.getparent()

    while current is not None:
        element_type = _TAG_TO_EVIDENCE_TYPE.get(local_name(current.tag))

        if element_type is not None:
            return build_record_id(
                xml_tree,
                current,
                element_type,
            )

        current = current.getparent()

    return None


def citation_label(
    element: Any,
    record_type: EvidenceType,
) -> str:
    """Build a concise display label for one NCC entity."""
    values: list[str] = []

    for field_name in ("sptc", "num"):
        value = structural_value(element, field_name)

        if value and value not in values:
            values.append(value)

    title = structural_value(element, "title")

    if title and title not in values:
        values.append(title)

    if record_type is EvidenceType.GLOSSARY_ENTRY:
        term = direct_child_text(element, "glossterm")

        if term and term not in values:
            values.append(term)

    if record_type is EvidenceType.GLOSSARY_ENTRY_VARIATION:
        term = direct_child_text(element, "glossterm")

        if term and term not in values:
            values.append(term)

    if values:
        return " ".join(values)

    return record_type.value.replace("_", " ").title()


def build_citation_path(
    xml_tree: Any,
    element: Any,
) -> list[CitationSegment]:
    """Build the structural citation path ending at element."""
    path: list[CitationSegment] = []
    current = element

    while current is not None:
        record_type = _TAG_TO_EVIDENCE_TYPE.get(local_name(current.tag))

        if record_type is not None:
            path.append(
                CitationSegment(
                    record_type=record_type,
                    record_id=build_record_id(
                        xml_tree,
                        current,
                        record_type,
                    ),
                    source_id=current.get("id"),
                    label=citation_label(
                        current,
                        record_type,
                    ),
                )
            )

        current = current.getparent()

    return list(reversed(path))


def build_citation(
    citation_path: list[CitationSegment],
) -> str:
    """Render a human-readable citation path."""
    return " > ".join(segment.label for segment in citation_path if segment.label)


def build_evidence_record(
    xml_tree: Any,
    element: Any,
    source_order: int,
) -> EvidenceRecord:
    """Convert one supported XML entity into a canonical record."""
    xml_tag = local_name(element.tag)
    record_type = _TAG_TO_EVIDENCE_TYPE[xml_tag]
    citation_path = build_citation_path(
        xml_tree,
        element,
    )

    attributes = {local_name(raw_name): value for raw_name, value in element.attrib.items()}

    return EvidenceRecord(
        record_id=build_record_id(
            xml_tree,
            element,
            record_type,
        ),
        source_id=element.get("id"),
        record_type=record_type,
        xml_tag=xml_tag,
        parent_record_id=nearest_parent_record_id(
            xml_tree,
            element,
        ),
        source_order=source_order,
        source_xpath=str(xml_tree.getpath(element)),
        sptc=structural_value(element, "sptc"),
        number=structural_value(element, "num"),
        title=structural_value(element, "title"),
        state=structural_value(element, "state"),
        building=structural_value(element, "building"),
        climate=structural_value(element, "climate"),
        category=structural_value(element, "category"),
        is_variation=record_type in _VARIATION_TYPES,
        text=extract_owned_text(element),
        citation=build_citation(citation_path),
        citation_path=citation_path,
        attributes=attributes,
        hrefs=collect_owned_attribute_values(
            element,
            "href",
        ),
        references=collect_owned_attribute_values(
            element,
            "reference",
        ),
        asset_paths=collect_owned_asset_paths(element),
        table_rows=extract_table_rows(element),
    )


def parse_canonical_records(
    xml_path: Path,
) -> list[EvidenceRecord]:
    """Parse all supported NCC entities in document order."""
    xml_tree = parse_ncc_xml(xml_path)
    root = xml_tree.getroot()

    records: list[EvidenceRecord] = []

    for element in root.iter():
        xml_tag = local_name(element.tag)

        if xml_tag not in _TAG_TO_EVIDENCE_TYPE:
            continue

        records.append(
            build_evidence_record(
                xml_tree=xml_tree,
                element=element,
                source_order=len(records),
            )
        )

    return records
