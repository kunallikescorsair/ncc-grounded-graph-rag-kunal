"""Deterministic traversal utilities for the NCC knowledge graph."""

from __future__ import annotations

from collections import deque
from typing import Literal

from ncc_grounded_graph_rag.graph.builder import NCCGraph
from ncc_grounded_graph_rag.schemas.graph import (
    GraphEdgeType,
)

Direction = Literal["out", "in", "both"]


def _require_node(
    graph: NCCGraph,
    node_id: str,
) -> None:
    """Raise a clear error when a graph node does not exist."""
    if node_id not in graph:
        raise KeyError(f"Graph node does not exist: {node_id}")


def _node_sort_key(
    graph: NCCGraph,
    node_id: str,
) -> tuple[int, str]:
    """Return deterministic ordering based on source order."""
    attributes = graph.nodes[node_id]

    source_order = attributes.get("source_order")

    if isinstance(source_order, int):
        return source_order, node_id

    return 10**12, node_id


def _edge_types_between(
    graph: NCCGraph,
    source: str,
    target: str,
) -> set[str]:
    """Return all relationship types between two nodes."""
    edge_data = graph.get_edge_data(
        source,
        target,
    )

    if edge_data is None:
        return set()

    return {str(attributes.get("edge_type")) for attributes in edge_data.values()}


def _has_allowed_edge(
    graph: NCCGraph,
    source: str,
    target: str,
    allowed_edge_types: set[str],
) -> bool:
    """Return whether two nodes have an allowed relationship."""
    return bool(
        _edge_types_between(
            graph,
            source,
            target,
        )
        & allowed_edge_types
    )


def _neighbours(
    graph: NCCGraph,
    node_id: str,
    allowed_edge_types: set[str],
    direction: Direction,
) -> list[str]:
    """Return deterministic neighbours matching edge constraints."""
    candidates: set[str] = set()

    if direction in {"out", "both"}:
        for target in graph.successors(node_id):
            if _has_allowed_edge(
                graph,
                node_id,
                target,
                allowed_edge_types,
            ):
                candidates.add(target)

    if direction in {"in", "both"}:
        for source in graph.predecessors(node_id):
            if _has_allowed_edge(
                graph,
                source,
                node_id,
                allowed_edge_types,
            ):
                candidates.add(source)

    return sorted(
        candidates,
        key=lambda candidate: _node_sort_key(
            graph,
            candidate,
        ),
    )


def get_parent(
    graph: NCCGraph,
    node_id: str,
) -> str | None:
    """Return the canonical parent of a node, if one exists."""
    _require_node(
        graph,
        node_id,
    )

    parents = [
        target
        for target in graph.successors(node_id)
        if (
            GraphEdgeType.CHILD_OF.value
            in _edge_types_between(
                graph,
                node_id,
                target,
            )
        )
    ]

    parents.sort(
        key=lambda parent: _node_sort_key(
            graph,
            parent,
        )
    )

    if len(parents) > 1:
        raise ValueError(f"Graph node has multiple canonical parents: {node_id} -> {parents}")

    if not parents:
        return None

    return parents[0]


def get_children(
    graph: NCCGraph,
    node_id: str,
) -> list[str]:
    """Return direct canonical children in source order."""
    _require_node(
        graph,
        node_id,
    )

    children = [
        target
        for target in graph.successors(node_id)
        if (
            GraphEdgeType.PARENT_OF.value
            in _edge_types_between(
                graph,
                node_id,
                target,
            )
        )
    ]

    return sorted(
        children,
        key=lambda child: _node_sort_key(
            graph,
            child,
        ),
    )


def get_ancestors(
    graph: NCCGraph,
    node_id: str,
) -> list[str]:
    """Return ancestors from nearest parent to graph root."""
    _require_node(
        graph,
        node_id,
    )

    ancestors: list[str] = []
    visited = {node_id}

    current = node_id

    while True:
        parent = get_parent(
            graph,
            current,
        )

        if parent is None:
            break

        if parent in visited:
            raise ValueError(f"Hierarchy cycle encountered while traversing from {node_id}")

        ancestors.append(parent)
        visited.add(parent)
        current = parent

    return ancestors


def get_descendants(
    graph: NCCGraph,
    node_id: str,
) -> list[str]:
    """Return descendants using deterministic breadth-first traversal."""
    _require_node(
        graph,
        node_id,
    )

    descendants: list[str] = []
    visited = {node_id}

    queue: deque[str] = deque(
        get_children(
            graph,
            node_id,
        )
    )

    while queue:
        current = queue.popleft()

        if current in visited:
            continue

        visited.add(current)
        descendants.append(current)

        for child in get_children(
            graph,
            current,
        ):
            if child not in visited:
                queue.append(child)

    return descendants


def get_outgoing_references(
    graph: NCCGraph,
    node_id: str,
) -> list[str]:
    """Return canonical records referenced by a node."""
    _require_node(
        graph,
        node_id,
    )

    targets = {
        target
        for target in graph.successors(node_id)
        if (
            GraphEdgeType.REFERENCES.value
            in _edge_types_between(
                graph,
                node_id,
                target,
            )
        )
    }

    return sorted(
        targets,
        key=lambda target: _node_sort_key(
            graph,
            target,
        ),
    )


def get_incoming_references(
    graph: NCCGraph,
    node_id: str,
) -> list[str]:
    """Return canonical records that reference a node."""
    _require_node(
        graph,
        node_id,
    )

    sources = {
        source
        for source in graph.predecessors(node_id)
        if (
            GraphEdgeType.REFERENCES.value
            in _edge_types_between(
                graph,
                source,
                node_id,
            )
        )
    }

    return sorted(
        sources,
        key=lambda source: _node_sort_key(
            graph,
            source,
        ),
    )


def expand_neighborhood(
    graph: NCCGraph,
    node_id: str,
    max_hops: int = 1,
    edge_types: set[GraphEdgeType] | None = None,
    direction: Direction = "both",
) -> list[str]:
    """Expand deterministically around a graph node."""
    _require_node(
        graph,
        node_id,
    )

    if max_hops < 0:
        raise ValueError("max_hops must be greater than or equal to 0")

    if max_hops == 0:
        return []

    selected_edge_types = edge_types if edge_types is not None else set(GraphEdgeType)

    allowed_values = {edge_type.value for edge_type in selected_edge_types}

    visited = {node_id}

    queue: deque[tuple[str, int]] = deque([(node_id, 0)])

    results: list[str] = []

    while queue:
        current, distance = queue.popleft()

        if distance >= max_hops:
            continue

        neighbours = _neighbours(
            graph=graph,
            node_id=current,
            allowed_edge_types=allowed_values,
            direction=direction,
        )

        for neighbour in neighbours:
            if neighbour in visited:
                continue

            visited.add(neighbour)
            results.append(neighbour)

            queue.append(
                (
                    neighbour,
                    distance + 1,
                )
            )

    return results


def shortest_path(
    graph: NCCGraph,
    source: str,
    target: str,
    edge_types: set[GraphEdgeType] | None = None,
    direction: Direction = "both",
) -> list[str] | None:
    """Return a deterministic shortest path under edge constraints."""
    _require_node(
        graph,
        source,
    )

    _require_node(
        graph,
        target,
    )

    if source == target:
        return [source]

    selected_edge_types = edge_types if edge_types is not None else set(GraphEdgeType)

    allowed_values = {edge_type.value for edge_type in selected_edge_types}

    queue: deque[str] = deque([source])

    previous: dict[str, str | None] = {source: None}

    while queue:
        current = queue.popleft()

        for neighbour in _neighbours(
            graph=graph,
            node_id=current,
            allowed_edge_types=allowed_values,
            direction=direction,
        ):
            if neighbour in previous:
                continue

            previous[neighbour] = current

            if neighbour == target:
                path = [target]
                cursor = target

                while previous[cursor] is not None:
                    parent = previous[cursor]

                    if parent is None:
                        break

                    path.append(parent)
                    cursor = parent

                path.reverse()

                return path

            queue.append(neighbour)

    return None
