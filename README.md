# Grounded Graph-RAG Assistant for NCC 2025

A production-style Graph-RAG system for navigating Australia's **National Construction Code (NCC) 2025 Volume One** using deterministic XML ingestion, dense retrieval, graph-based context expansion, local LLM generation, evidence-level citations, grounding policy checks, evaluation, FastAPI and a Streamlit demo.

The project was built to explore a core question:

> Can an AI assistant answer questions about a large, structured regulatory document while exposing exactly which NCC evidence it used?

The system does not treat the NCC as an unstructured PDF or send the entire document to an LLM. It parses the underlying XML into canonical evidence records, models structural relationships as a graph, retrieves semantically relevant seed records, expands them through NCC relationships, and requires generated answers to cite the supplied evidence.

---

## Highlights

- Parses NCC 2025 Volume One XML into deterministic canonical evidence records
- Builds a typed NCC knowledge graph with structural and reference relationships
- Uses **BAAI/bge-small-en-v1.5** for dense semantic retrieval
- Expands vector seeds through graph relationships for Graph-RAG context
- Packages retrieved evidence into stable `[E1]`, `[E2]`, ... identifiers
- Generates grounded answers using local **Gemma 3 4B through Ollama**
- Validates model citations against the exact supplied evidence
- Applies deterministic `accepted`, `abstained`, or `blocked` grounding decisions
- Evaluates retrieval, citation faithfulness, claim grounding and answer relevance separately
- Exposes the pipeline through **FastAPI**
- Provides an interactive **Streamlit** chat interface
- Includes **210 automated tests** with Ruff and strict mypy checks

---

## Demo

The screenshots below follow a single question through the full application:

> **What safeguards must a building provide to prevent the spread of fire?**

### Grounded NCC question answering

![Grounded NCC 2025 Assistant](docs/assets/screenshots/01-demo-overview.png)

A user asks a multi-provision NCC question and receives an answer with explicit evidence citations and a deterministic grounding-policy outcome.

The interface also exposes the active local model, retrieval configuration and pipeline timings instead of presenting the LLM as a black box.

### Inspectable NCC evidence

![Grounded NCC evidence](docs/assets/screenshots/02-grounded-evidence.png)

Each generated `[E#]` citation resolves to a canonical NCC evidence record with:

- its NCC citation path
- SPTC identifier where available
- record type
- canonical record ID
- retrieval provenance

The example shows evidence reached through both direct vector retrieval and graph expansion.

### Graph-RAG context

![Retrieved Graph-RAG context](docs/assets/screenshots/03-graph-context.png)

The production pipeline retrieves five dense vector seeds and expands them through NCC graph relationships into a bounded 20-record context.

The interface exposes the resulting:

- evidence IDs
- record types
- SPTC identifiers
- NCC citation paths
- graph origins

This makes the retrieval process inspectable rather than hiding the context supplied to the language model.

---

## Architecture

```mermaid
flowchart TD
    A[NCC 2025 XML / XSD] --> B[Deterministic XML Parser]
    B --> C[Canonical Evidence Records]

    C --> D[NCC Knowledge Graph]
    C --> E[BGE Vector Index]

    Q[User Question] --> F[BGE Vector Retrieval]
    E --> F

    F --> G[Top-k Seed Records]
    G --> H[Graph Context Expansion]
    D --> H

    H --> I[Ordered Grounded Evidence<br/>E1 ... En]
    I --> J[Grounded Prompt]
    J --> K[Gemma 3 4B via Ollama]

    K --> L[Citation Validation]
    I --> L

    L --> M[Grounding Policy]
    M --> N[NCCQAService]

    N --> O[FastAPI]
    O --> P[Streamlit UI]
```

### Request flow

```text
Question
   ↓
BGE dense retrieval
   ↓
Top-5 seed records
   ↓
Graph traversal / context expansion
   ↓
Up to 20 NCC evidence records
   ↓
Stable [E#] grounded context
   ↓
Gemma 3 4B via Ollama
   ↓
Citation validation
   ↓
Grounding policy
   ↓
NCCQAResponse
   ↓
FastAPI
   ↓
Streamlit
```

For a more detailed architecture description, see:

```text
docs/architecture.md
```

---

## Why Graph-RAG?

NCC provisions are not independent text chunks.

Relevant information can be distributed across:

- clauses and subclauses
- parent and child provisions
- neighbouring provisions
- definitions
- referenced provisions
- explanatory callouts
- structural relationships within the NCC hierarchy

Dense retrieval is effective at finding strong initial records, but one semantic match may not contain all relevant supporting context.

This project therefore uses vector search for **seed retrieval** and the NCC graph for **context expansion**.

For example, a fire-spread question may retrieve primary fire-resistance provisions as dense vector seeds while graph traversal adds:

- parent clauses
- related sibling provisions
- referenced definitions
- supporting requirements

This allows the system to combine semantic relevance with document structure.

---

## Data pipeline

The NCC source data is treated as structured data rather than plain text.

```text
contents.xml
    ↓
XML structure inspection
    ↓
deterministic parsing
    ↓
canonical EvidenceRecord objects
    ↓
integrity validation
    ├──→ knowledge graph
    └──→ answer-bearing retrieval corpus
              ↓
         BGE embeddings
              ↓
         persisted vector index
```

The project currently produces **5,520 canonical NCC evidence records**.

The production retrieval corpus contains **4,942 answer-bearing records**.

The NCC graph contains approximately:

- **5,607 nodes**
- **20,645 edges**

Raw NCC data, processed records, generated indexes and evaluation reports are intentionally excluded from Git and reproduced locally.

---

## Canonical evidence model

The central representation is `EvidenceRecord`.

Important fields include:

```text
record_id
source_id
record_type
xml_tag
parent_record_id
source_order
source_xpath
sptc
number
title
state
building
climate
category
is_variation
text
citation
citation_path
attributes
hrefs
references
asset_paths
table_rows
```

The canonical representation gives retrieval, graph construction, evaluation and generation a common deterministic source of truth.

It also preserves traceability back to the original NCC XML.

For more detail, see:

```text
docs/data-contracts.md
```

---

## Knowledge graph

The NCC graph is implemented using a NetworkX `MultiDiGraph`.

Graph relationships model structural connections including:

```text
parent
child
sibling
reference
```

Graph context is not used as a replacement for dense retrieval.

Instead:

```text
dense retrieval
      ↓
seed records
      ↓
graph expansion
      ↓
bounded grounded context
```

This allows the system to recover related records that may not independently rank highly through semantic similarity.

---

## Retrieval

The repository implements multiple retrieval approaches:

- BM25 lexical retrieval
- BGE dense retrieval
- hybrid reciprocal-rank fusion
- graph-context expansion
- topology-based reranking experiments
- query-aware graph reranking experiments

The final application uses BGE dense retrieval as the primary seed retriever.

### Production retrieval configuration

```text
Embedding model:
BAAI/bge-small-en-v1.5

Seed k:
5

Graph context limit:
20
```

The final graph-context configuration uses round-robin expansion without the experimental rerankers in the production path.

---

## Grounded generation

Retrieved graph evidence is converted into a deterministic context packet:

```text
[E1] NCC evidence record
[E2] NCC evidence record
[E3] NCC evidence record
...
```

The language model is instructed to:

- answer only from supplied NCC evidence
- cite substantive claims
- use the supplied evidence identifiers
- avoid inventing unsupported information
- explicitly abstain when the supplied evidence does not support an answer

Example:

```text
A building is to be provided with safeguards to prevent fire spread ... [E1].
```

The generated answer is then processed independently of the LLM.

---

## Citation validation

The citation validator checks that:

- citation syntax is valid
- every cited `[E#]` exists in the exact supplied context
- malformed citations are rejected
- unknown evidence IDs are rejected
- the generation result corresponds to the same context used for generation

Canonical adjacent citations such as:

```text
[E1][E2]
```

are supported.

The parser also tolerates grouped citations such as:

```text
[E1, E2]
```

although the grounded prompt instructs the model to use the canonical adjacent style.

### Structural validity versus semantic support

A valid citation means:

> the cited evidence identifier exists in the context supplied to the model.

It does **not** automatically mean:

> the cited evidence semantically supports every part of the generated claim.

Semantic citation quality is evaluated separately.

---

## Grounding policy

The deterministic policy produces one of three outcomes:

| Status | Meaning |
|---|---|
| `accepted` | Substantive answer contains structurally valid supplied-evidence citations |
| `abstained` | Model explicitly states that the supplied evidence is insufficient |
| `blocked` | Answer violates grounding or citation rules |

The required abstention prefix is:

```text
INSUFFICIENT_EVIDENCE:
```

Examples of blocking conditions include:

- malformed citations
- unknown evidence IDs
- substantive output without evidence citations
- attempting an answer when no evidence was supplied
- mixing the abstention marker with cited substantive NCC content

The policy is deterministic and runs outside the language model.

---

## Evaluation

The system is evaluated at several different levels rather than using one vague "accuracy" score.

This distinction is important because:

```text
good retrieval
      ≠
good generation

valid citation syntax
      ≠
semantic citation support

supported claim
      ≠
relevant claim
```

---

## Consolidated grounded-QA benchmark

Configuration:

| Setting | Value |
|---|---:|
| Model | `gemma3:4b` |
| Golden queries | 10 |
| BGE seed k | 5 |
| Graph context limit | 20 |
| Ollama context length | 8192 |
| Temperature | 0.0 |
| Seed | 42 |

---

### Retrieval coverage

| Metric | Result |
|---|---:|
| Primary context recall | **1.000** |
| Support context recall | **1.000** |

On this manually labelled 10-query benchmark, the final graph-context pipeline retrieved all labelled primary and support evidence.

This does **not** mean the system has 100% NCC accuracy.

It means that, for this small labelled benchmark, all manually identified primary and supporting records appeared in the final context.

---

### Generation policy

| Metric | Result |
|---|---:|
| Accepted answers | **10 / 10** |
| Abstained | 0 / 10 |
| Blocked | 0 / 10 |
| Citation structural validity | **1.000** |

Structural citation validity establishes that the model cited evidence that existed in its supplied context.

It does not prove that every citation semantically supports the associated claim.

---

### Citation faithfulness

Manual review covered **48 claim-citation pairs**.

| Metric | Result |
|---|---:|
| Strictly supported | **45.8%** |
| Supported or partially supported | **70.8%** |
| Unsupported citation rate | **29.2%** |

Review labels were:

```text
supported
partially_supported
unsupported
not_assessable
```

---

### Claim grounding

Manual review covered **33 generated cited claims**.

| Metric | Result |
|---|---:|
| Directly supported | **63.6%** |
| Partially supported only | 18.2% |
| Unsupported only | 18.2% |
| Over-cited | 21.2% |

This metric asks:

> Is the generated claim actually supported by the evidence the model cited?

---

### Answer relevance

| Metric | Result |
|---|---:|
| Directly relevant claims | **63.6%** |
| Partially relevant | 24.2% |
| Irrelevant | 12.1% |

Relevance is evaluated independently from grounding.

A claim can therefore be:

```text
supported and relevant
supported but irrelevant
unsupported but relevant
unsupported and irrelevant
```

---

### Strict combined metric

A claim must be both:

1. directly supported by at least one reviewed citation, and
2. directly relevant to the user's question.

| Metric | Result |
|---|---:|
| Directly grounded + directly relevant | **42.4%** |

This stricter result is intentionally reported alongside the stronger retrieval metrics.

It shows that, on this benchmark, the remaining limitations are no longer simply:

> Did retrieval find the labelled evidence?

They include:

- evidence selection
- citation scope
- generation faithfulness
- over-citation
- answer relevance

---

### Benchmark latency

| Stage | Average |
|---|---:|
| Retrieval | 0.304 s |
| Generation | 19.011 s |
| Total | 19.316 s |

Latency was measured using the local `gemma3:4b` Ollama generation pipeline.

Individual warm interactive runs can be substantially faster, so the benchmark average is reported rather than selected fast runs.

---

## Failure analysis

Manual review identified recurring failure modes:

```text
scope_drift_between_similar_provisions
normative_strengthening
omitted_exception_or_qualification
incorrect_cross_reference
distorted_definition
heading_only_citation
irrelevant_over_citation
answer_relevance_drift
```

These findings influenced how the application is presented.

The interface exposes:

- the generated answer
- the grounding-policy outcome
- cited evidence
- canonical citation paths
- graph provenance
- complete retrieved context

instead of presenting model output as an opaque authoritative answer.

---

## Example

Question:

```text
What safeguards must a building provide to prevent the spread of fire?
```

The assistant can retrieve evidence such as:

```text
C1F2 Prevention of fire spread
```

and:

```text
C1P2 Spread of fire
```

along with related smoke-management provisions and referenced definitions.

A generated answer cites the request-local evidence identifiers:

```text
... prevent fire spread ... [E1][E2][E5] ...
```

The UI then resolves those IDs back to their canonical NCC records so the user can inspect the source evidence.

---

## Project structure

```text
ncc-grounded-graph-rag-kunal/
├── data/
│   ├── raw/                    # NCC source bundle (not committed)
│   ├── interim/                # generated intermediate data
│   ├── processed/              # canonical records (generated)
│   └── sources/                # source metadata
│
├── artifacts/
│   ├── evaluations/            # generated evaluation artifacts
│   ├── graphs/                 # generated graph artifacts
│   ├── indexes/                # persisted vector indexes
│   └── reports/                # generated benchmark reports
│
├── evaluation/
│   ├── golden/                 # manually labelled evaluation queries
│   └── reviews/                # manual grounding/relevance reviews
│
├── docs/
│   ├── assets/
│   │   └── screenshots/
│   ├── architecture.md
│   ├── data-contracts.md
│   ├── evaluation-plan.md
│   ├── responsible-ai.md
│   └── decisions/
│
├── notebooks/                  # exploratory analysis only
│
├── scripts/
│   ├── ask_ncc.py
│   ├── build_benchmark_summary.py
│   ├── build_canonical_records.py
│   ├── build_citation_review_dataset.py
│   ├── build_claim_relevance_review.py
│   ├── build_data_inventory.py
│   ├── build_graph.py
│   ├── build_vector_index.py
│   ├── evaluate_citation_review.py
│   ├── evaluate_claim_grounding.py
│   ├── evaluate_claim_relevance.py
│   ├── evaluate_graph_context.py
│   ├── evaluate_grounded_qa.py
│   ├── evaluate_retrieval.py
│   ├── run_api.py
│   └── ...
│
├── src/ncc_grounded_graph_rag/
│   ├── ingestion/              # NCC XML inspection and parsing
│   ├── schemas/                # canonical Pydantic contracts
│   ├── validation/             # record and graph integrity
│   ├── graph/                  # graph construction and traversal
│   ├── retrieval/              # lexical, dense, hybrid and Graph-RAG
│   ├── generation/             # prompts, LLM adapters, citations and policy
│   ├── evaluation/             # benchmark and review metrics
│   ├── application/            # stable grounded QA service
│   ├── api/                    # FastAPI layer
│   └── ui/                     # Streamlit client and interface
│
└── tests/
    ├── test_smoke.py
    └── unit/
```

The notebooks are exploratory only.

Reusable implementation lives under:

```text
src/
```

---

## Technology stack

### Core

- Python 3.12
- Pydantic v2
- lxml
- NetworkX
- NumPy
- PyYAML

### Retrieval

- Sentence Transformers
- `BAAI/bge-small-en-v1.5`
- dense vector similarity
- BM25
- reciprocal-rank fusion experiments
- graph traversal and context expansion

### Generation

- Ollama
- Gemma 3 4B
- optional OpenAI adapter
- deterministic grounded prompts
- evidence-level citation validation
- deterministic abstention and blocking policy

### Application

- FastAPI
- HTTPX
- Streamlit

### Engineering quality

- uv
- pytest
- Ruff
- strict mypy

---

## Local setup

### Requirements

- Python **3.12**
- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/)
- NCC 2025 Volume One source data

### Install dependencies

```bash
uv sync
```

### Pull the default local language model

```bash
ollama pull gemma3:4b
```

The default application path uses local Ollama generation and does not require a paid LLM API.

---

## Environment configuration

An example environment file is provided:

```text
.env.example
```

The Streamlit application can optionally target another FastAPI address using:

```bash
NCC_API_URL=http://127.0.0.1:8000
```

When this environment variable is not set, the UI defaults to:

```text
http://127.0.0.1:8000
```

---

## NCC source data

The local project expects the NCC 2025 Volume One v1.2 source bundle under:

```text
data/raw/ncc-2025-volume-one-v1.2/
```

The source bundle used during development contained:

```text
contents.xml
images/
schema/
```

Raw NCC data is deliberately excluded from the Git repository.

Generated canonical records, vector indexes, graphs and benchmark reports are also excluded from Git so they are treated as reproducible artifacts rather than source code.

---

## Build the local artifacts

The repository contains scripts for the major pipeline stages.

A typical local build sequence is:

```bash
uv run python scripts/build_data_inventory.py
uv run python scripts/inspect_xml_structure.py
uv run python scripts/build_canonical_records.py
uv run python scripts/validate_canonical_records.py
uv run python scripts/build_graph.py
uv run python scripts/validate_graph.py
uv run python scripts/build_vector_index.py
```

The production application expects at least:

```text
data/processed/canonical_records.jsonl

artifacts/indexes/ncc_bge_small_en_v1_5.npz
```

to exist locally.

---

## Ask a question from the CLI

After the local artifacts have been built and Ollama is available:

```bash
uv run python scripts/ask_ncc.py \
  "What does FRL mean?"
```

For the complete machine-readable response:

```bash
uv run python scripts/ask_ncc.py \
  "What does FRL mean?" \
  --json
```

The CLI uses the same production application service as the HTTP application.

---

## Run the FastAPI service

Start the backend:

```bash
uv run python scripts/run_api.py
```

The default local server is:

```text
http://127.0.0.1:8000
```

### Endpoints

```text
GET  /health
GET  /config
POST /ask
```

Interactive OpenAPI documentation is available at:

```text
http://127.0.0.1:8000/docs
```

### Example request

```bash
curl -X POST \
  http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What does FRL mean?"}'
```

---

## Run the Streamlit demo

Keep the FastAPI backend running.

In a second terminal:

```bash
uv run streamlit run \
  src/ncc_grounded_graph_rag/ui/app.py
```

Then open:

```text
http://localhost:8501
```

The UI communicates with FastAPI over HTTP.

It does not directly import or bypass the production QA pipeline.

The runtime separation is:

```text
Streamlit UI
     ↓ HTTP
FastAPI
     ↓
NCCQAService
     ↓
Vector Retrieval
     ↓
Graph Expansion
     ↓
Grounded Generation
     ↓
Citation Validation
     ↓
Grounding Policy
```

---

## Run the tests

Run the complete test suite:

```bash
uv run pytest
```

Current suite:

```text
210 passed
```

### Production-code quality gate

The notebooks are exploratory and are intentionally excluded from the production-code Ruff gate.

Run:

```bash
uv run ruff format --check src tests scripts && \
uv run ruff check src tests scripts && \
uv run mypy src tests scripts && \
uv run pytest
```

Expected result:

```text
Ruff formatting clean
Ruff lint clean
mypy clean
210 tests passed
```

The project uses strict mypy configuration.

---

## Evaluation scripts

The repository separates retrieval evaluation from generation evaluation.

Important scripts include:

```text
scripts/evaluate_retrieval.py
scripts/evaluate_graph_context.py
scripts/evaluate_graph_context_budgets.py
scripts/evaluate_query_aware_graph_context.py
scripts/evaluate_grounded_qa.py
scripts/evaluate_citation_review.py
scripts/evaluate_claim_grounding.py
scripts/evaluate_claim_relevance.py
scripts/build_benchmark_summary.py
```

This separation makes it possible to distinguish:

```text
retrieval failure
        ≠
citation failure
        ≠
claim-grounding failure
        ≠
answer-relevance failure
```

That distinction is particularly important for RAG evaluation.

---

## Design decisions

### Deterministic parsing before LLM extraction

The source is structured XML.

Where the NCC explicitly provides hierarchy, identifiers and references, the project extracts those structures deterministically rather than asking an LLM to rediscover them.

---

### Canonical evidence before retrieval

All downstream components operate on a stable evidence representation rather than repeatedly parsing raw XML.

This simplifies:

- retrieval
- graph construction
- evaluation
- citation mapping
- application responses

---

### BGE for seed retrieval

Dense BGE retrieval performed strongly on the manually labelled retrieval benchmark and became the production seed retriever.

BM25 and hybrid reciprocal-rank-fusion implementations remain in the repository as evaluated alternatives.

---

### Graph expansion after retrieval

The graph is used to recover structurally related evidence that may not rank highly through semantic similarity alone.

This separates:

```text
semantic candidate discovery
```

from:

```text
structural context recovery
```

---

### Stable evidence IDs

Generation receives ordered evidence with deterministic request-local IDs:

```text
E1
E2
E3
...
```

This allows model citations to resolve directly back to canonical NCC records.

---

### Local model by default

The default production adapter uses:

```text
gemma3:4b
```

through Ollama.

An OpenAI adapter is also implemented, but the main application can run locally without paid generation.

---

### Provider-neutral generation

`GroundedAnswerGenerator` depends on a language-model protocol rather than a specific external API.

This allows model adapters to change without rewriting:

- context construction
- prompting
- citation validation
- grounding policy
- application logic

---

### Thin application boundaries

`NCCQAService` acts as the stable application boundary.

FastAPI does not implement retrieval or model logic.

Similarly, Streamlit communicates with FastAPI over HTTP.

This keeps:

```text
retrieval
generation
application
HTTP
UI
```

as separate concerns.

---

### Evaluation beyond retrieval recall

The project deliberately does not stop evaluation after retrieval.

It separately evaluates:

- context recall
- citation structure
- citation faithfulness
- claim grounding
- answer relevance

This exposes failures that would be hidden by reporting only retrieval metrics.

---

## Limitations

This project is a grounded navigation and research prototype.

It is **not**:

- a compliance certification system
- a substitute for the official NCC
- legal advice
- professional building advice
- proof that a generated answer is universally correct

Known limitations include:

- unsupported or partially supported generated claims
- over-citation
- scope drift between similar NCC provisions
- omission of qualifications or exceptions
- normative strengthening of source wording
- incorrect generated cross-references
- locally expensive LLM generation
- evaluation based on a relatively small manually reviewed benchmark

The evaluation results are intentionally reported with these limitations rather than presenting retrieval recall or citation syntax as overall system accuracy.

---

## Responsible use

For decisions involving:

- building compliance
- design approval
- certification
- engineering safety
- legal interpretation

users should verify information against the official NCC and appropriate qualified professionals.

The assistant is intended to help users **navigate and inspect relevant NCC evidence**, not replace authoritative interpretation.

See:

```text
docs/responsible-ai.md
docs/evaluation-plan.md
docs/data-contracts.md
docs/architecture.md
```

for additional project documentation.

---

## Data and content considerations

NCC source content is not committed to this repository.

The local source bundle is treated as external source data and the repository stores only code, evaluation definitions and documentation necessary to reproduce the technical pipeline.

Users are responsible for obtaining and using NCC material in accordance with the relevant source terms and rights.

---

## Future work

Potential extensions include:

- larger manually reviewed NCC evaluation sets
- explicit unanswerable-query benchmarks
- improved evidence selection after graph expansion
- citation entailment scoring
- claim-level generation constraints
- explicit state and building-class filtering
- improved handling of NCC variations and exceptions
- context compression
- smaller and faster local models
- broader local-model comparison
- persistent production deployment
- richer graph visualisation in the UI
- additional NCC volumes
- domain-expert evaluation

---

## Project status

The current implementation includes:

- deterministic NCC ingestion
- canonical evidence modelling
- record-integrity validation
- graph construction and validation
- lexical retrieval
- dense vector retrieval
- hybrid retrieval experiments
- Graph-RAG expansion
- graph-reranking experiments
- grounded local generation
- optional OpenAI generation adapter
- citation validation
- deterministic grounding and abstention policy
- retrieval evaluation
- graph-context evaluation
- end-to-end grounded-QA evaluation
- manual citation-faithfulness review
- claim-grounding evaluation
- answer-relevance evaluation
- consolidated benchmark reporting
- production QA application service
- CLI interface
- FastAPI service
- Streamlit demo
- technical documentation
- **210 automated tests**

The project is now a complete local portfolio prototype.

The main opportunities for further work are broader evaluation, generation-quality improvements and deployment rather than creation of another parallel RAG pipeline.

---

## License and attribution

The original software in this repository is released under the **MIT License**.

National Construction Code content is external material and is not relicensed
under the project's MIT License. Raw NCC source files are not distributed by
this repository.

See:

```text
LICENSE
THIRD_PARTY_NOTICES.md
data/README.md
```

for software licensing, NCC attribution and data-handling details.

## Disclaimer

This repository is an independent technical project built for research, learning and software-engineering demonstration purposes.

NCC content belongs to its respective rights holders.

The National Construction Code should be accessed and interpreted through its official sources for authoritative use.