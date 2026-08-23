"""Production construction of the local grounded NCC QA service."""

from __future__ import annotations

from pathlib import Path

from ncc_grounded_graph_rag.application.qa_generation import (
    GroundedGenerationAdapter,
)
from ncc_grounded_graph_rag.application.qa_service import (
    NCCQAService,
)
from ncc_grounded_graph_rag.generation.ollama_model import (
    DEFAULT_OLLAMA_CONTEXT_LENGTH,
    DEFAULT_OLLAMA_HOST,
    DEFAULT_OLLAMA_MODEL,
    OllamaLanguageModel,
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

DEFAULT_QA_MAX_OUTPUT_TOKENS = 500

DEFAULT_CANONICAL_RECORDS_PATH = Path("data/processed/canonical_records.jsonl")

DEFAULT_VECTOR_INDEX_PATH = Path("artifacts/indexes/ncc_bge_small_en_v1_5.npz")


def default_project_root() -> Path:
    """Return the repository root from the installed source tree."""
    return Path(__file__).resolve().parents[3]


def build_local_qa_service(
    *,
    project_root: Path | None = None,
    model_name: str = DEFAULT_OLLAMA_MODEL,
    ollama_host: str = DEFAULT_OLLAMA_HOST,
    max_output_tokens: int = (DEFAULT_QA_MAX_OUTPUT_TOKENS),
    model_context_length: int = (DEFAULT_OLLAMA_CONTEXT_LENGTH),
    seed_k: int = DEFAULT_SEED_K,
    context_limit: int = (DEFAULT_CONTEXT_LIMIT),
    device: str | None = None,
) -> NCCQAService:
    """Construct the production local NCC Graph-RAG service."""
    root = default_project_root() if project_root is None else project_root.resolve()

    canonical_records_path = root / DEFAULT_CANONICAL_RECORDS_PATH

    vector_index_path = root / DEFAULT_VECTOR_INDEX_PATH

    if not canonical_records_path.is_file():
        raise FileNotFoundError(f"Canonical NCC records do not exist: {canonical_records_path}")

    if not vector_index_path.is_file():
        raise FileNotFoundError(f"BGE vector index does not exist: {vector_index_path}")

    all_records = load_canonical_records(canonical_records_path)

    if not all_records:
        raise ValueError("Canonical NCC record corpus is empty")

    retrieval_records = select_answer_bearing_records(all_records)

    if not retrieval_records:
        raise ValueError("Answer-bearing retrieval corpus is empty")

    graph, _ = build_ncc_graph(all_records)

    vector_index = load_vector_index(vector_index_path)

    encoder = SentenceTransformerBGEEncoder(
        model_name=(vector_index.model_name),
        query_prefix=(vector_index.query_prefix),
        device=device,
    )

    vector_retriever = VectorRetriever(
        records=retrieval_records,
        index=vector_index,
        encoder=encoder,
    )

    graph_retriever = GraphContextRetriever(
        records=all_records,
        graph=graph,
        vector_retriever=(vector_retriever),
        seed_k=seed_k,
        context_limit=context_limit,
    )

    model = OllamaLanguageModel(
        model_name=model_name,
        max_output_tokens=(max_output_tokens),
        context_length=(model_context_length),
        host=ollama_host,
    )

    generation_adapter = GroundedGenerationAdapter(model=model)

    return NCCQAService(
        search_function=(graph_retriever.search),
        generate_function=(generation_adapter),
    )
