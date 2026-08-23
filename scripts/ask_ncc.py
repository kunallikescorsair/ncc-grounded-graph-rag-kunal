"""Ask one question through the production local NCC Graph-RAG service."""

from __future__ import annotations

import argparse
from pathlib import Path

from ncc_grounded_graph_rag.application.factory import (
    DEFAULT_QA_MAX_OUTPUT_TOKENS,
    build_local_qa_service,
)
from ncc_grounded_graph_rag.generation.ollama_model import (
    DEFAULT_OLLAMA_CONTEXT_LENGTH,
    DEFAULT_OLLAMA_HOST,
    DEFAULT_OLLAMA_MODEL,
)
from ncc_grounded_graph_rag.retrieval.graph_context import (
    DEFAULT_CONTEXT_LIMIT,
    DEFAULT_SEED_K,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=("Ask one question through the local grounded NCC 2025 assistant.")
    )

    parser.add_argument(
        "question",
        help="Question about NCC 2025 Volume One.",
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_OLLAMA_MODEL,
    )

    parser.add_argument(
        "--ollama-host",
        default=DEFAULT_OLLAMA_HOST,
    )

    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=(DEFAULT_QA_MAX_OUTPUT_TOKENS),
    )

    parser.add_argument(
        "--ollama-context-length",
        type=int,
        default=(DEFAULT_OLLAMA_CONTEXT_LENGTH),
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
        help=("Optional embedding device, for example cpu, mps or cuda."),
    )

    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the complete response as JSON.",
    )

    return parser.parse_args()


def main() -> None:
    """Run one real grounded NCC question."""
    args = parse_args()

    project_root = Path(__file__).resolve().parents[1]

    service = build_local_qa_service(
        project_root=project_root,
        model_name=args.model,
        ollama_host=args.ollama_host,
        max_output_tokens=(args.max_output_tokens),
        model_context_length=(args.ollama_context_length),
        seed_k=args.seed_k,
        context_limit=args.context_limit,
        device=args.device,
    )

    response = service.ask(args.question)

    if args.json:
        print(response.model_dump_json(indent=2))
        return

    print("Grounded NCC answer")
    print()

    print(
        "Question:",
        response.question,
    )

    print(
        "Model:",
        response.model_name,
    )

    print(
        "Status:",
        response.status,
    )

    if response.policy_reason:
        print(
            "Policy:",
            response.policy_reason,
        )

    print()
    print("Answer")
    print()
    print(response.answer_text)

    print()
    print("Cited evidence")

    if not response.cited_evidence:
        print("  None")
    else:
        for evidence in response.cited_evidence:
            print(f"  [{evidence.evidence_id}] {evidence.citation}")

            print(f"      record: {evidence.record_id}")

    print()
    print("Retrieval")

    print(
        "  Seeds:",
        response.seed_count,
    )

    print(
        "  Context records:",
        response.context_count,
    )

    print(
        "  Retrieval:",
        f"{response.retrieval_seconds:.3f}s",
    )

    print(
        "  Generation:",
        f"{response.generation_seconds:.3f}s",
    )

    print(
        "  Total:",
        f"{response.total_seconds:.3f}s",
    )


if __name__ == "__main__":
    main()
