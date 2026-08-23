"""Streamlit interface for the grounded NCC 2025 assistant."""

from __future__ import annotations

import os
from typing import Any

import streamlit as st

from ncc_grounded_graph_rag.application.qa_service import (
    NCCQAResponse,
    QAEvidenceItem,
)
from ncc_grounded_graph_rag.ui.client import (
    NCCAPIClient,
    NCCAPIError,
)

DEFAULT_API_URL = "http://127.0.0.1:8000"


st.set_page_config(
    page_title="Grounded NCC 2025 Assistant",
    page_icon="🏗️",
    layout="wide",
)


@st.cache_resource
def get_api_client(
    base_url: str,
) -> NCCAPIClient:
    """Create one persistent API client per URL."""
    return NCCAPIClient(base_url=base_url)


def render_status(
    response: NCCQAResponse,
) -> None:
    """Render the grounding-policy outcome."""
    if response.status == "accepted":
        st.success("Grounded answer accepted by the citation policy.")

    elif response.status == "abstained":
        st.warning("The assistant abstained because the supplied NCC evidence was insufficient.")

    else:
        st.error("The generated answer was blocked by the grounding policy.")

    if response.policy_reason:
        st.caption(response.policy_reason)


def render_evidence(
    evidence: QAEvidenceItem,
) -> None:
    """Render one cited NCC evidence record."""
    heading = f"[{evidence.evidence_id}] {evidence.citation}"

    with st.expander(
        heading,
        expanded=False,
    ):
        st.write(evidence.text)

        metadata = []

        if evidence.sptc:
            metadata.append(f"SPTC: {evidence.sptc}")

        metadata.append(f"Type: {evidence.record_type.value}")

        metadata.append(f"Record: {evidence.record_id}")

        st.caption(" · ".join(metadata))

        origin_sources = sorted({origin.source for origin in evidence.origins})

        st.caption("Retrieved via: " + ", ".join(origin_sources))


def render_context_table(
    response: NCCQAResponse,
) -> None:
    """Render a compact overview of retrieved graph context."""
    rows: list[dict[str, Any]] = []

    for evidence in response.evidence:
        rows.append(
            {
                "Evidence": (evidence.evidence_id),
                "Type": (evidence.record_type.value),
                "SPTC": (evidence.sptc or ""),
                "Citation": (evidence.citation),
                "Origins": ", ".join(sorted({origin.source for origin in evidence.origins})),
            }
        )

    st.dataframe(
        rows,
        use_container_width=True,
        hide_index=True,
    )


def render_response(
    response: NCCQAResponse,
) -> None:
    """Render one complete grounded QA response."""
    render_status(response)

    if response.status == "blocked":
        with st.expander(
            "Blocked model output",
            expanded=False,
        ):
            st.write(response.answer_text)
    else:
        st.markdown(response.answer_text)

    st.subheader("Cited NCC evidence")

    if not response.cited_evidence:
        st.caption("No NCC evidence was cited.")
    else:
        for evidence in response.cited_evidence:
            render_evidence(evidence)

    st.subheader("Pipeline details")

    metric_columns = st.columns(4)

    metric_columns[0].metric(
        "Retrieved",
        str(response.context_count),
    )

    metric_columns[1].metric(
        "Vector seeds",
        str(response.seed_count),
    )

    metric_columns[2].metric(
        "Retrieval",
        (f"{response.retrieval_seconds:.2f}s"),
    )

    metric_columns[3].metric(
        "Generation",
        (f"{response.generation_seconds:.2f}s"),
    )

    st.caption(f"Total pipeline latency: {response.total_seconds:.2f}s")

    with st.expander(
        "Inspect retrieved graph context",
        expanded=False,
    ):
        render_context_table(response)


def render_history() -> None:
    """Render questions and responses retained in session state."""
    history = st.session_state.get(
        "history",
        [],
    )

    for item in history:
        with st.chat_message("user"):
            st.write(item["question"])

        response = NCCQAResponse.model_validate(item["response"])

        with st.chat_message("assistant"):
            render_response(response)


def main() -> None:
    """Run the Streamlit application."""
    st.title("Grounded NCC 2025 Assistant")

    st.caption(
        "Graph-RAG question answering over "
        "NCC 2025 Volume One with explicit "
        "evidence citations and deterministic "
        "grounding checks."
    )

    with st.sidebar:
        st.header("System")

        default_api_url = os.getenv(
            "NCC_API_URL",
            DEFAULT_API_URL,
        )

        api_url = st.text_input(
            "FastAPI URL",
            value=default_api_url,
        )

        st.caption("The UI communicates with the FastAPI application over HTTP.")

    try:
        client = get_api_client(api_url)

        health = client.health()

        config = client.config()

    except (
        NCCAPIError,
        ValueError,
    ) as error:
        with st.sidebar:
            st.error("API unavailable")

            st.caption(str(error))

        st.error(
            "The Grounded NCC API is not available. Start the FastAPI server and reload this page."
        )

        st.code("uv run python scripts/run_api.py")

        st.stop()

    with st.sidebar:
        if health.service_ready:
            st.success("API connected")
        else:
            st.warning("API connected but QA service is not ready")

        st.metric(
            "Model",
            config.model_name,
        )

        st.write(f"**Seed k:** {config.seed_k}")

        st.write(f"**Context limit:** {config.context_limit}")

        st.write(f"**Model context:** {config.model_context_length}")

        st.write(f"**Max output tokens:** {config.max_output_tokens}")

        st.divider()

        st.caption(
            "This is a grounded navigation "
            "assistant, not a compliance "
            "certification or legal advice tool."
        )

    if "history" not in st.session_state:
        st.session_state.history = []

    if not st.session_state.history:
        st.info(
            "Try: “What does FRL mean?”, "
            "“What is a Class 2 building?”, "
            "or ask about a specific NCC "
            "Volume One provision."
        )

    render_history()

    question = st.chat_input(
        "Ask about NCC 2025 Volume One",
        max_chars=1000,
    )

    if question is None:
        return

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving NCC evidence and generating a grounded answer..."):
            try:
                response = client.ask(question)

            except NCCAPIError as error:
                st.error("The NCC API could not complete the request.")

                st.caption(str(error))

                return

        render_response(response)

    st.session_state.history.append(
        {
            "question": question,
            "response": (response.model_dump(mode="json")),
        }
    )


if __name__ == "__main__":
    main()
