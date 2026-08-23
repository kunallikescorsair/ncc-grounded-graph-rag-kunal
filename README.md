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

Dense retrieval is effective at finding a strong initial record, but a single semantic match may not contain all supporting context.

This project therefore uses vector search for **seed retrieval** and the NCC graph for **context expansion**.

For example, a question about fire resistance may retrieve the primary fire provision as a vector seed, while graph traversal can add related definitions, referenced provisions, parent clauses and supporting requirements.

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

Raw NCC data, processed records, generated indexes and evaluation reports are intentionally excluded from Git and are reproduced locally.

---

## Grounded generation

Retrieved graph evidence is converted into a deterministic context packet:

```text
[E1] NCC evidence record
[E2] NCC evidence record
[E3] NCC evidence record
...
```

The language model is instructed to answer only from the supplied evidence and cite claims using these identifiers.

Example:

```text
FRL stands for Fire Resistance Level [E1][E4].
```

The generated answer is then processed independently of the LLM.

### Citation validation

The citation validator checks that:

- citation syntax is valid
- every cited `[E#]` exists in the supplied context
- malformed citations are rejected
- unknown evidence IDs are rejected

Both canonical adjacent citations such as:

```text
[E1][E2]
```

and tolerant grouped parsing such as:

```text
[E1, E2]
```

are supported by the validator.

### Grounding policy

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

This policy is deliberately deterministic and separate from the language model.

---

## Evaluation

The system is evaluated at several different levels rather than using a single vague "accuracy" score.

### Consolidated grounded-QA benchmark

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

### Retrieval coverage

| Metric | Result |
|---|---:|
| Primary context recall | **1.000** |
| Support context recall | **1.000** |

On this manually labelled 10-query benchmark, the final graph-context pipeline retrieved all labelled primary and support evidence.

This does **not** mean the system has 100% NCC accuracy.

### Generation policy

| Metric | Result |
|---|---:|
| Accepted answers | **10 / 10** |
| Abstained | 0 / 10 |
| Blocked | 0 / 10 |
| Citation structural validity | **1.000** |

Structural citation validity only establishes that the model cited evidence that actually existed in its supplied context. It does not prove that every citation semantically supports the claim.

### Citation faithfulness

Manual review covered **48 claim-citation pairs**.

| Metric | Result |
|---|---:|
| Strictly supported | **45.8%** |
| Supported or partially supported | **70.8%** |
| Unsupported citation rate | **29.2%** |

### Claim grounding

Manual review covered **33 generated cited claims**.

| Metric | Result |
|---|---:|
| Directly supported | **63.6%** |
| Partially supported only | 18.2% |
| Unsupported only | 18.2% |
| Over-cited | 21.2% |

### Answer relevance

| Metric | Result |
|---|---:|
| Directly relevant claims | **63.6%** |
| Partially relevant | 24.2% |
| Irrelevant | 12.1% |

### Strict combined metric

A claim must be both:

1. directly supported by at least one reviewed citation, and
2. directly relevant to the user's question.

| Metric | Result |
|---|---:|
| Directly grounded + directly relevant | **42.4%** |

This stricter result is intentionally reported alongside the stronger retrieval metrics.

It shows that, on this benchmark, the main remaining limitations are no longer simply "did retrieval find the labelled evidence?" but include:

- evidence selection
- citation scope
- generation faithfulness
- over-citation
- answer relevance

### Benchmark latency

| Stage | Average |
|---|---:|
| Retrieval | 0.304 s |
| Generation | 19.011 s |
| Total | 19.316 s |

Latency was measured using the local `gemma3:4b` Ollama generation pipeline.

Individual warm runs can be substantially faster, so the benchmark average is reported instead of cherry-picking the fastest run.

---

## Failure analysis

Manual review identified recurring failure modes:

- `scope_drift_between_similar_provisions`
- `normative_strengthening`
- `omitted_exception_or_qualification`
- `incorrect_cross_reference`
- `distorted_definition`
- `heading_only_citation`
- `irrelevant_over_citation`
- `answer_relevance_drift`

These findings influenced the project architecture.

For example, the application exposes cited evidence and retrieved graph context instead of presenting model output as an opaque answer.

---

## Example

Question:

```text
What does FRL mean?
```

Example answer:

```text
FRL stands for Fire Resistance Level [E1][E4][E5].
```

The application then exposes the cited canonical evidence records, including entries such as:

```text
[E1]
NCC 2025 Volume One
Definitions > Abbreviations > FRL

FRL Fire Resistance Level
```

and:

```text
[E4]
Definitions > Glossary > Fire-resistance level (FRL)
```

The Streamlit interface also shows:

- grounding-policy result
- cited NCC evidence
- record type
- NCC citation path
- graph retrieval origins
- retrieved-record count
- vector-seed count
- retrieval latency
- generation latency
- complete graph-context inspection

---

## Project structure

```text
ncc-grounded-graph-rag-kunal/
├── data/
│   ├── raw/                    # NCC source bundle (not committed)
│   ├── processed/              # canonical records (generated)
│   └── sources/                # source metadata
│
├── evaluation/
│   ├── golden/                 # manually labelled evaluation queries
│   └── reviews/                # manual grounding/relevance reviews
│
├── docs/
│   ├── architecture.md
│   ├── data-contracts.md
│   ├── evaluation-plan.md
│   ├── responsible-ai.md
│   └── decisions/
│
├── notebooks/                  # exploratory analysis only
│
├── scripts/
│   ├── build_canonical_records.py
│   ├── build_graph.py
│   ├── build_vector_index.py
│   ├── evaluate_retrieval.py
│   ├── evaluate_graph_context.py
│   ├── evaluate_grounded_qa.py
│   ├── build_benchmark_summary.py
│   ├── ask_ncc.py
│   └── run_api.py
│
├── src/ncc_grounded_graph_rag/
│   ├── ingestion/              # NCC XML inspection and parsing
│   ├── schemas/                # canonical Pydantic contracts
│   ├── validation/             # record and graph integrity
│   ├── graph/                  # graph construction and traversal
│   ├── retrieval/              # lexical, dense, hybrid and Graph-RAG
│   ├── generation/             # prompts, LLM adapters, citations, policy
│   ├── evaluation/             # benchmark and review metrics
│   ├── application/            # stable QA service
│   ├── api/                    # FastAPI layer
│   └── ui/                     # Streamlit HTTP client and interface
│
└── tests/
    └── unit/
```

The notebooks are exploratory only. Reusable implementation lives under `src/`.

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
- cosine similarity
- BM25
- reciprocal-rank fusion experiments
- graph traversal and context expansion

### Generation

- Ollama
- Gemma 3 4B
- optional OpenAI adapter
- deterministic grounded prompts
- evidence-level citation validation
- deterministic abstention / blocking policy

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

The default production path uses local Ollama generation and does not require a paid LLM API.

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

Generated canonical records, vector indexes, graphs and benchmark reports are also excluded from Git so that they are treated as reproducible artifacts rather than source code.

---

## Build the local artifacts

The repository contains reproducible scripts for each major pipeline stage.

A typical build sequence is:

```bash
uv run python scripts/build_data_inventory.py
uv run python scripts/inspect_xml_structure.py
uv run python scripts/build_canonical_records.py
uv run python scripts/validate_canonical_records.py
uv run python scripts/build_graph.py
uv run python scripts/validate_graph.py
uv run python scripts/build_vector_index.py
```

The production application expects the canonical record corpus and persisted BGE vector index to exist locally.

---

## Ask a question from the CLI

After the local artifacts have been built and Ollama is available:

```bash
uv run python scripts/ask_ncc.py \
  "What does FRL mean?"
```

For the complete machine-readable application response:

```bash
uv run python scripts/ask_ncc.py \
  "What does FRL mean?" \
  --json
```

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

Interactive OpenAPI documentation is available locally at:

```text
http://127.0.0.1:8000/docs
```

Example:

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

The UI communicates with FastAPI over HTTP. It does not import or bypass the application pipeline.

This separation keeps the architecture:

```text
UI
 ↓ HTTP
FastAPI
 ↓
NCCQAService
 ↓
Retrieval + Graph-RAG + Generation + Grounding
```

---

## Run the tests

```bash
uv run pytest
```

Current suite:

```text
210 passed
```

Full quality gate:

```bash
uv run ruff format . && \
uv run ruff check . --fix && \
uv run ruff format . && \
uv run ruff check . && \
uv run mypy src tests scripts && \
uv run pytest
```

The project uses strict mypy configuration.

---

## Evaluation scripts

The repository separates retrieval evaluation from generation evaluation.

Examples include:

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

Where the NCC explicitly provides hierarchy, identifiers and references, the project extracts these deterministically rather than asking an LLM to rediscover them.

### BGE for seed retrieval

Dense retrieval performed strongly on the manually labelled retrieval benchmark and became the production seed retriever.

BM25 and hybrid reciprocal-rank-fusion implementations remain in the repository as evaluated alternatives.

### Graph expansion after retrieval

The graph is used to recover structurally related evidence that may not rank highly through semantic similarity alone.

### Stable evidence IDs

Generation receives ordered evidence with deterministic IDs:

```text
E1, E2, E3, ...
```

This allows model citations to resolve directly back to canonical NCC records.

### Local model by default

The default production adapter uses:

```text
gemma3:4b
```

through Ollama.

An OpenAI adapter is also implemented, but the main demo can run locally without paid generation.

### Thin API and UI layers

The FastAPI route calls the stable application service rather than implementing retrieval itself.

Similarly, the Streamlit application communicates with FastAPI over HTTP.

This keeps retrieval, generation and UI concerns separated.

---

## Limitations

This project is a grounded navigation and research prototype.

It is **not**:

- a compliance certification system
- a substitute for the official NCC
- legal or professional building advice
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

For decisions involving building compliance, design approval, certification, safety or legal interpretation, users should verify information against the official NCC and appropriate qualified professionals.

The assistant is intended to help users **navigate and inspect relevant NCC evidence**, not replace authoritative interpretation.

See:

```text
docs/responsible-ai.md
docs/evaluation-plan.md
docs/data-contracts.md
```

for additional project documentation.

---

## Future work

Potential extensions include:

- larger manually reviewed NCC evaluation sets
- improved evidence selection after graph expansion
- citation entailment scoring
- claim-level generation constraints
- explicit state and building-class filtering
- better handling of NCC variations and exceptions
- context compression
- smaller/faster local models
- persistent production deployment
- richer graph visualisation in the UI
- support for additional NCC volumes

---

## Project status

The current implementation includes:

- deterministic NCC ingestion
- canonical evidence modelling
- graph construction and validation
- lexical, vector and hybrid retrieval
- Graph-RAG expansion
- grounded local generation
- citation validation
- deterministic grounding policy
- retrieval and generation evaluation
- production application service
- FastAPI API
- Streamlit demo
- 210 automated tests

The remaining work is primarily documentation, presentation and broader evaluation rather than creation of another parallel RAG pipeline.

---

## Disclaimer

This repository is an independent technical project built for research, learning and software-engineering demonstration purposes.

NCC content belongs to its respective rights holders. The National Construction Code should be accessed and interpreted through its official sources for authoritative use.
