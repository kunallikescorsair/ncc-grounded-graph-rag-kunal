"""Smoke-test the end-to-end grounded NCC generation pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from ncc_grounded_graph_rag.generation.context import (
    build_grounded_context,
)
from ncc_grounded_graph_rag.generation.generator import (
    GroundedAnswerGenerator,
)
from ncc_grounded_graph_rag.generation.policy import (
    evaluate_grounding_policy,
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


class FixedResponseLanguageModel:
    """CLI-only deterministic model for integration smoke tests."""

    def __init__(
        self,
        response: str,
    ) -> None:
        self._response = response

    @property
    def model_name(self) -> str:
        """Return deterministic test-model identity."""
        return "fixed-response-test-model"

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """Return the response supplied on the command line."""
        del system_prompt
        del user_prompt

        return self._response


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=("Run the grounded NCC pipeline with a fixed test-model response.")
    )

    parser.add_argument(
        "query",
        help="NCC question.",
    )

    parser.add_argument(
        "--mock-response",
        required=True,
        help=("Fixed answer returned by the test language model."),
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
    )

    return parser.parse_args()


def main() -> None:
    """Run retrieval, grounding and generation."""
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

    retrieval_response = graph_retriever.search(args.query)

    context = build_grounded_context(retrieval_response)

    model = FixedResponseLanguageModel(response=args.mock_response)

    generator = GroundedAnswerGenerator(model=model)

    result = generator.generate(context)

    policy = evaluate_grounding_policy(
        result,
        context,
    )

    validation = policy.citation_validation

    print(
        "Model:",
        result.model_name,
    )

    print(
        "Evidence records:",
        result.evidence_count,
    )

    print(
        "Evidence IDs:",
        ", ".join(result.evidence_ids),
    )

    print()

    print("===== RAW GROUNDED ANSWER =====")

    print(result.answer_text)

    print()
    print("===== GROUNDING POLICY =====")

    print(
        "Decision:",
        policy.decision,
    )

    print(
        "Acceptable:",
        policy.is_acceptable,
    )

    print(
        "Reason:",
        policy.reason,
    )

    print()
    print("===== CITATION VALIDATION =====")

    print(
        "Valid:",
        validation.is_valid,
    )

    print(
        "Cited evidence IDs:",
        (", ".join(validation.cited_evidence_ids) or "none"),
    )

    print(
        "Invalid evidence IDs:",
        (", ".join(validation.invalid_evidence_ids) or "none"),
    )

    print(
        "Malformed citations:",
        (", ".join(validation.malformed_citations) or "none"),
    )

    if validation.citations:
        print()
        print("Resolved NCC citations:")

        for citation in validation.citations:
            print(f"  [{citation.evidence_id}] {citation.citation}")


if __name__ == "__main__":
    main()
