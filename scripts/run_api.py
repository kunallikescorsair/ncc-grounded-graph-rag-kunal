"""Run the local grounded NCC FastAPI service."""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from ncc_grounded_graph_rag.api.app import (
    create_api_app,
)
from ncc_grounded_graph_rag.api.schemas import (
    APIConfig,
)
from ncc_grounded_graph_rag.application.factory import (
    DEFAULT_QA_MAX_OUTPUT_TOKENS,
    build_local_qa_service,
)
from ncc_grounded_graph_rag.application.qa_service import (
    NCCQAService,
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
        description=("Run the local grounded NCC 2025 FastAPI service.")
    )

    parser.add_argument(
        "--host",
        default="127.0.0.1",
    )

    parser.add_argument(
        "--port",
        type=int,
        default=8000,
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

    args = parser.parse_args()

    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")

    return args


def main() -> None:
    """Start the local NCC API."""
    args = parse_args()

    project_root = Path(__file__).resolve().parents[1]

    config = APIConfig(
        model_name=args.model,
        seed_k=args.seed_k,
        context_limit=args.context_limit,
        model_context_length=(args.ollama_context_length),
        max_output_tokens=(args.max_output_tokens),
    )

    def service_factory() -> NCCQAService:
        """Construct the production QA pipeline once."""
        return build_local_qa_service(
            project_root=project_root,
            model_name=args.model,
            ollama_host=args.ollama_host,
            max_output_tokens=(args.max_output_tokens),
            model_context_length=(args.ollama_context_length),
            seed_k=args.seed_k,
            context_limit=(args.context_limit),
            device=args.device,
        )

    app = create_api_app(
        config=config,
        service_factory=(service_factory),
    )

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
