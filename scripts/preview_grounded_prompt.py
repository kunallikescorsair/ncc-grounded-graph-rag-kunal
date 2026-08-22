"""Preview deterministic grounded NCC evidence and prompts."""

from __future__ import annotations

import argparse
from pathlib import Path

from ncc_grounded_graph_rag.generation.context import (
    build_grounded_context,
)
from ncc_grounded_graph_rag.generation.prompt import (
    build_grounded_prompt,
)
from ncc_grounded_graph_rag.graph.builder import (
    build_ncc_graph,
)
from ncc_grounded_graph_rag.retrieval.graph_context import (
    DEFAULT_CONTEXT_LIMIT,
    DEFAULT_SEED_K,
    GraphContextRetriever,
)
from ncc_grounded_graph_rag.retrieval.scope import (
    select_answer_bearing_records,
)
from ncc_grounded_graph_rag.retrieval.vector import (
    SentenceTransformerBGEEncoder,
    VectorRetriever,
    load_vector_index,
)
from ncc_grounded_graph_rag.validation.record_integrity import (
    load_canonical_records,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=("Preview the grounded prompt that would be supplied to an NCC answer model.")
    )

    parser.add_argument(
        "query",
        help="NCC question to retrieve evidence for.",
    )

    parser.add_argument(
        "--seed-k",
        type=int,
        default=DEFAULT_SEED_K,
    )

    parser.add_argument(
        "--context-limit",
        type=int,
        default=DEFAULT_CONTEXT_LIMIT,
    )

    parser.add_argument(
        "--device",
        default=None,
        help=("Optional SentenceTransformers device such as cpu, mps, or cuda."),
    )

    return parser.parse_args()


def main() -> None:
    """Retrieve evidence and print the grounded prompt."""
    args = parse_args()

    project_root = Path(__file__).resolve().parents[1]

    canonical_records_path = project_root / "data" / "processed" / "canonical_records.jsonl"

    vector_index_path = project_root / "artifacts" / "indexes" / "ncc_bge_small_en_v1_5.npz"

    all_records = load_canonical_records(canonical_records_path)

    retrieval_records = select_answer_bearing_records(all_records)

    graph, _ = build_ncc_graph(all_records)

    vector_index = load_vector_index(vector_index_path)

    encoder = SentenceTransformerBGEEncoder(
        model_name=vector_index.model_name,
        query_prefix=vector_index.query_prefix,
        device=args.device,
    )

    vector_retriever = VectorRetriever(
        records=retrieval_records,
        index=vector_index,
        encoder=encoder,
    )

    graph_retriever = GraphContextRetriever(
        records=all_records,
        graph=graph,
        vector_retriever=vector_retriever,
        seed_k=args.seed_k,
        context_limit=args.context_limit,
    )

    response = graph_retriever.search(args.query)

    context = build_grounded_context(response)

    prompt = build_grounded_prompt(context)

    print(
        "Grounded evidence records:",
        context.evidence_count,
    )

    print()

    print("===== SYSTEM PROMPT =====")

    print(prompt.system_prompt)

    print("===== USER PROMPT =====")

    print(prompt.user_prompt)


if __name__ == "__main__":
    main()
