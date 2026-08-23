# Architecture

## Overview

The Grounded Graph-RAG Assistant for NCC 2025 is structured as a set of independent layers:

```mermaid
flowchart TD
    A[NCC 2025 XML / XSD] --> B[Ingestion]
    B --> C[Canonical Evidence Records]

    C --> D[Knowledge Graph]
    C --> E[Answer-Bearing Retrieval Corpus]

    E --> F[BGE Vector Index]

    Q[Question] --> G[BGE Retrieval]
    F --> G

    G --> H[Top-k Vector Seeds]
    H --> I[Graph Context Expansion]
    D --> I

    I --> J[Grounded Context E1..En]
    J --> K[Grounded Prompt]
    K --> L[Language Model]

    L --> M[Citation Validation]
    J --> M

    M --> N[Grounding Policy]
    N --> O[NCCQAService]
    O --> P[FastAPI]
    P --> R[Streamlit UI]
```

## Architectural layers

### Ingestion

Package:

```text
src/ncc_grounded_graph_rag/ingestion/
```

Responsibilities:

- inspect the NCC XML structure
- parse deterministic NCC hierarchy and metadata
- extract answer-bearing content
- preserve structural source order
- resolve NCC links and referenced assets
- produce canonical evidence records

The ingestion layer does not use an LLM for information already represented explicitly in XML.

---

### Canonical evidence

Canonical NCC information is represented using `EvidenceRecord`.

These records are the common data contract shared by:

- graph construction
- retrieval
- evaluation
- grounding
- citations

The source NCC hierarchy is preserved using fields such as:

```text
record_id
record_type
source_order
source_xpath
sptc
number
title
citation
citation_path
parent_record_id
references
```

This allows downstream components to trace retrieved evidence back to its structured NCC origin.

---

### Knowledge graph

Package:

```text
src/ncc_grounded_graph_rag/graph/
```

The NCC graph is implemented using a NetworkX `MultiDiGraph`.

Graph relationships capture structural connections such as:

- parent
- child
- sibling
- reference

The production graph contains approximately:

```text
5,607 nodes
20,645 edges
```

The graph is used primarily for retrieval-time context expansion rather than as a replacement for semantic retrieval.

---

### Retrieval

Package:

```text
src/ncc_grounded_graph_rag/retrieval/
```

The project contains several retrieval strategies:

```text
BM25 lexical retrieval
BGE dense vector retrieval
hybrid reciprocal-rank fusion
graph context expansion
experimental graph reranking
query-aware graph reranking
```

The production configuration uses:

```text
BAAI/bge-small-en-v1.5
seed_k = 5
context_limit = 20
```

Dense BGE retrieval selects initial evidence records.

Graph traversal then adds related NCC records around those seeds.

This produces a context containing both semantically relevant evidence and structurally related supporting evidence.

---

### Grounded generation

Package:

```text
src/ncc_grounded_graph_rag/generation/
```

The retrieved graph context is converted into ordered evidence:

```text
E1
E2
E3
...
```

These IDs are stable within one generation request.

The grounded prompt tells the model to answer only from supplied NCC evidence and cite claims using the evidence identifiers.

The default language model is:

```text
gemma3:4b
```

running locally through Ollama.

An optional OpenAI adapter is also implemented.

---

### Citation validation

Generated `[E#]` references are parsed independently from the language model.

Validation checks:

- valid citation syntax
- cited evidence exists in the exact supplied context
- unknown evidence IDs
- malformed evidence citations
- consistency between generation and context

Citation validation is structural.

A structurally valid citation does not by itself prove semantic entailment.

Semantic citation quality is assessed separately during evaluation.

---

### Grounding policy

The deterministic grounding policy produces:

```text
accepted
abstained
blocked
```

Examples of blocking conditions include:

- malformed citations
- unknown evidence IDs
- substantive output without citations
- attempting an answer with no supplied evidence
- mixing an abstention marker with cited substantive content

Explicit abstention uses:

```text
INSUFFICIENT_EVIDENCE:
```

The policy runs after model generation and is not controlled by the LLM.

---

### Application service

Package:

```text
src/ncc_grounded_graph_rag/application/
```

`NCCQAService` is the stable application boundary.

Its responsibility is:

```text
question
    ↓
retrieval
    ↓
generation
    ↓
grounding result
    ↓
NCCQAResponse
```

It hides BGE, NetworkX, Ollama, prompts and citation implementation details from API or UI consumers.

---

### FastAPI

Package:

```text
src/ncc_grounded_graph_rag/api/
```

Public endpoints:

```text
GET  /health
GET  /config
POST /ask
```

The expensive QA service is initialized once during FastAPI application lifespan.

Routes remain thin and delegate grounded question answering to `NCCQAService`.

---

### Streamlit

Package:

```text
src/ncc_grounded_graph_rag/ui/
```

The Streamlit interface is a true HTTP client of FastAPI.

It does not import the retrieval or generation pipeline directly.

The UI displays:

- question history
- grounding status
- generated answer
- cited NCC evidence
- graph retrieval origins
- pipeline latency
- complete retrieved context

---

## Production request path

```text
User
 ↓
Streamlit
 ↓ HTTP
FastAPI /ask
 ↓
NCCQAService
 ↓
GraphContextRetriever
 ├── BGE vector retrieval
 └── graph expansion
 ↓
GroundedAnswerGenerator
 ↓
Gemma 3 4B / Ollama
 ↓
Citation validation
 ↓
Grounding policy
 ↓
NCCQAResponse
 ↓
FastAPI JSON
 ↓
Streamlit
```

## Design principles

The implementation follows several principles:

1. Deterministic extraction before probabilistic extraction.
2. Retrieval and generation are evaluated separately.
3. Citation syntax is not treated as semantic correctness.
4. The application exposes supporting evidence rather than hiding it.
5. Model providers remain behind a provider-neutral interface.
6. API and UI layers do not implement RAG logic.
7. Evaluation failures are retained as documented limitations rather than hidden.
