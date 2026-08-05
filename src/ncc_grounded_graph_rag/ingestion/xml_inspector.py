"""Inspect NCC XML structure, links, schemas and SVG assets."""

from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from lxml import etree  # type: ignore[import-untyped]

from ncc_grounded_graph_rag.schemas.xml_inspection import (
    LinkIntegrityReport,
    SvgIntegrityReport,
    XmlInspectionReport,
    XsdDependencyRecord,
    XsdValidationResult,
)

_CANDIDATE_ATTRIBUTE_NAMES = {
    "href",
    "id",
    "publishing-id",
    "reference",
    "src",
}

_XSD_NAMESPACES = {
    "xs": "http://www.w3.org/2001/XMLSchema",
}


def local_name(xml_name: str) -> str:
    """Return an XML element or attribute name without its namespace."""
    return str(etree.QName(xml_name).localname)


def create_xml_parser() -> Any:
    """Create a secure parser suitable for the supplied NCC corpus."""
    return etree.XMLParser(
        resolve_entities=False,
        no_network=True,
        recover=False,
        remove_blank_text=False,
        huge_tree=True,
    )


def parse_xml(xml_path: Path) -> Any:
    """Parse a well-formed XML document without network access."""
    if not xml_path.is_file():
        raise FileNotFoundError(f"XML file does not exist: {xml_path}")

    return etree.parse(
        str(xml_path),
        create_xml_parser(),
    )


def _normalise_namespace_map(
    namespace_map: dict[str | None, str],
) -> dict[str, str]:
    """Convert namespace prefixes to JSON-compatible string keys."""
    return {
        prefix if prefix is not None else "_default": namespace
        for prefix, namespace in namespace_map.items()
    }


def _sorted_counter(counter: Counter[str]) -> dict[str, int]:
    """Convert a counter into a deterministically ordered dictionary."""
    return {key: counter[key] for key in sorted(counter)}


def _collect_attribute_values(
    root: Any,
    attribute_name: str,
) -> list[str]:
    """Collect all values for one namespace-insensitive attribute."""
    return [
        value
        for element in root.iter()
        for raw_name, value in element.attrib.items()
        if local_name(raw_name) == attribute_name
    ]


def _collect_candidate_attribute_samples(
    root: Any,
    *,
    sample_limit: int = 5,
) -> dict[str, list[str]]:
    """Collect a small deterministic sample for key attributes."""
    samples: dict[str, list[str]] = {
        attribute_name: [] for attribute_name in sorted(_CANDIDATE_ATTRIBUTE_NAMES)
    }

    for element in root.iter():
        for raw_name, value in element.attrib.items():
            attribute_name = local_name(raw_name)

            if attribute_name not in samples:
                continue

            values = samples[attribute_name]

            if value not in values and len(values) < sample_limit:
                values.append(value)

    return {attribute_name: values for attribute_name, values in samples.items() if values}


def inspect_link_integrity(root: Any) -> LinkIntegrityReport:
    """Inspect element IDs, fragment links and reference attributes."""
    id_values = _collect_attribute_values(root, "id")
    publishing_id_values = _collect_attribute_values(root, "publishing-id")
    href_values = _collect_attribute_values(root, "href")
    reference_values = _collect_attribute_values(root, "reference")

    id_counts = Counter(id_values)
    id_set = set(id_values)

    duplicate_ids = sorted(element_id for element_id, count in id_counts.items() if count > 1)

    fragment_targets = [href.removeprefix("#") for href in href_values if href.startswith("#")]

    external_hrefs = [href for href in href_values if not href.startswith("#")]

    unresolved_fragment_targets = sorted(set(fragment_targets) - id_set)

    unresolved_fragment_target_set = set(unresolved_fragment_targets)
    unresolved_source_types: Counter[str] = Counter()
    unresolved_occurrences = 0

    for element in root.iter():
        element_type = local_name(element.tag)

        for raw_name, value in element.attrib.items():
            if local_name(raw_name) != "href":
                continue

            if not value.startswith("#"):
                continue

            target = value.removeprefix("#")

            if target not in unresolved_fragment_target_set:
                continue

            unresolved_occurrences += 1
            unresolved_source_types[element_type] += 1

    unresolved_reference_targets = sorted(set(reference_values) - id_set)

    return LinkIntegrityReport(
        id_occurrences=len(id_values),
        unique_ids=len(id_set),
        duplicate_ids=duplicate_ids,
        publishing_id_occurrences=len(publishing_id_values),
        unique_publishing_ids=len(set(publishing_id_values)),
        href_occurrences=len(href_values),
        internal_fragment_occurrences=len(fragment_targets),
        external_href_occurrences=len(external_hrefs),
        unique_fragment_targets=len(set(fragment_targets)),
        unresolved_fragment_target_count=len(unresolved_fragment_targets),
        unresolved_fragment_occurrences=unresolved_occurrences,
        unresolved_fragment_targets=unresolved_fragment_targets,
        unresolved_fragment_source_types=_sorted_counter(unresolved_source_types),
        reference_occurrences=len(reference_values),
        unique_reference_targets=len(set(reference_values)),
        unresolved_reference_targets=unresolved_reference_targets,
    )


def inspect_xsd_dependencies(
    schema_directory: Path,
) -> list[XsdDependencyRecord]:
    """Inspect include and import declarations in supplied XSD files."""
    if not schema_directory.is_dir():
        raise FileNotFoundError(f"Schema directory does not exist: {schema_directory}")

    dependencies: list[XsdDependencyRecord] = []

    for xsd_path in sorted(schema_directory.glob("*.xsd")):
        xsd_tree = etree.parse(
            str(xsd_path),
            create_xml_parser(),
        )
        xsd_root = xsd_tree.getroot()

        includes = [
            str(value)
            for value in xsd_root.xpath(
                "./xs:include/@schemaLocation",
                namespaces=_XSD_NAMESPACES,
            )
        ]

        imports = [
            str(value)
            for value in xsd_root.xpath(
                "./xs:import/@schemaLocation",
                namespaces=_XSD_NAMESPACES,
            )
        ]

        dependencies.append(
            XsdDependencyRecord(
                file_name=xsd_path.name,
                target_namespace=xsd_root.get("targetNamespace"),
                includes=includes,
                imports=imports,
            )
        )

    return dependencies


def validate_xml_schema(
    xml_tree: Any,
    schema_path: Path,
) -> XsdValidationResult:
    """Attempt XSD compilation and validation without hiding failures."""
    if not schema_path.is_file():
        raise FileNotFoundError(f"Main XSD file does not exist: {schema_path}")

    errors: list[str] = []

    try:
        schema_document = etree.parse(
            str(schema_path),
            create_xml_parser(),
        )
        xml_schema = etree.XMLSchema(schema_document)
        xml_valid = bool(xml_schema.validate(xml_tree))

        if not xml_valid:
            errors = [
                (f"{error.filename}:{error.line}:{error.column} — {error.message}")
                for error in xml_schema.error_log
            ]

        return XsdValidationResult(
            schema_path=str(schema_path.resolve()),
            schema_compiled=True,
            xml_valid=xml_valid,
            errors=errors,
        )

    except etree.XMLSchemaParseError as exc:
        errors = [
            (f"{error.filename}:{error.line}:{error.column} — {error.message}")
            for error in exc.error_log
        ]

        return XsdValidationResult(
            schema_path=str(schema_path.resolve()),
            schema_compiled=False,
            xml_valid=None,
            errors=errors,
        )


def inspect_svg_integrity(
    root: Any,
    image_directory: Path,
) -> SvgIntegrityReport:
    """Compare SVG values in XML attributes with available SVG files."""
    if not image_directory.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {image_directory}")

    svg_reference_values: set[str] = set()

    for element in root.iter():
        for value in element.attrib.values():
            if ".svg" in value.lower():
                svg_reference_values.add(value)

    referenced_svg_names = {Path(reference).name for reference in svg_reference_values}

    available_svg_names = {path.name for path in image_directory.glob("*.svg")}

    return SvgIntegrityReport(
        xml_svg_reference_values=len(svg_reference_values),
        unique_referenced_svg_files=len(referenced_svg_names),
        available_svg_files=len(available_svg_names),
        missing_svg_files=sorted(referenced_svg_names - available_svg_names),
        unreferenced_svg_files=sorted(available_svg_names - referenced_svg_names),
    )


def inspect_xml_corpus(
    xml_path: Path,
    schema_directory: Path,
    image_directory: Path,
) -> XmlInspectionReport:
    """Build a complete structural inspection report for the corpus."""
    xml_tree = parse_xml(xml_path)
    root = xml_tree.getroot()

    element_counts: Counter[str] = Counter(local_name(element.tag) for element in root.iter())

    attribute_counts: Counter[str] = Counter(
        local_name(raw_name) for element in root.iter() for raw_name in element.attrib
    )

    top_level_child_names = [local_name(child.tag) for child in root]

    main_schema_path = schema_directory / "ncc.xsd"

    return XmlInspectionReport(
        generated_at=datetime.now(UTC),
        source_path=str(xml_path.resolve()),
        root_raw_tag=str(root.tag),
        root_local_name=local_name(root.tag),
        root_attributes={local_name(name): value for name, value in root.attrib.items()},
        namespace_map=_normalise_namespace_map(root.nsmap),
        top_level_child_count=len(root),
        top_level_child_names=top_level_child_names,
        total_elements=sum(element_counts.values()),
        unique_element_types=len(element_counts),
        element_counts=_sorted_counter(element_counts),
        unique_attribute_types=len(attribute_counts),
        attribute_counts=_sorted_counter(attribute_counts),
        candidate_attribute_samples=(_collect_candidate_attribute_samples(root)),
        link_integrity=inspect_link_integrity(root),
        xsd_dependencies=inspect_xsd_dependencies(schema_directory),
        xsd_validation=validate_xml_schema(
            xml_tree,
            main_schema_path,
        ),
        svg_integrity=inspect_svg_integrity(
            root,
            image_directory,
        ),
    )


def write_xml_inspection_report(
    report: XmlInspectionReport,
    output_path: Path,
) -> None:
    """Write the inspection report as formatted UTF-8 JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        report.model_dump_json(indent=2),
        encoding="utf-8",
    )
