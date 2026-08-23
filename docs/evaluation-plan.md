# Evaluation Plan

## Purpose

The evaluation strategy separates retrieval quality from generation quality.

A RAG system can retrieve correct evidence and still generate an unsupported answer.

Likewise, an answer can contain syntactically valid citations that do not semantically support its claims.

For that reason, evaluation is divided into several layers.

---

## 1. Retrieval evaluation

The project evaluates:

```text
BM25
BGE dense retrieval
Hybrid reciprocal-rank fusion
Graph-RAG context expansion
Experimental graph reranking
Query-aware graph reranking
```

Core retrieval metrics include:

```text
Recall@1
Recall@3
Recall@5
MRR
primary context recall
support context recall
```

Dense BGE retrieval became the production seed retriever.

---

## 2. Graph-context evaluation

Graph evaluation distinguishes:

```text
primary evidence
support evidence
```

The purpose is to measure whether graph traversal adds evidence that semantic seed retrieval alone misses.

Production configuration:

```text
seed retriever: BGE
seed_k: 5
context_limit: 20
expansion: round-robin graph traversal
```

On the final manually labelled 10-query graph benchmark:

```text
Primary context recall: 1.000
Support context recall: 1.000
```

The benchmark is small and should not be interpreted as universal NCC coverage.

---

## 3. End-to-end grounded QA

The full pipeline evaluates:

```text
retrieval
→ graph context
→ generation
→ citation validation
→ grounding policy
```

Final benchmark configuration:

```text
Model: gemma3:4b
Queries: 10
Seed k: 5
Context limit: 20
Model context: 8192
Temperature: 0.0
Seed: 42
```

Observed policy outcomes:

```text
Accepted: 10 / 10
Abstained: 0
Blocked: 0
Citation structural validity: 1.000
```

These policy metrics measure deterministic structural rules, not semantic claim correctness.

---

## 4. Citation faithfulness

A manual review dataset evaluates individual claim-citation pairs.

Review set:

```text
33 cited claims
48 claim-citation pairs
```

Labels:

```text
supported
partially_supported
unsupported
not_assessable
```

Results:

```text
Supported:             22 / 48
Partially supported:   12 / 48
Unsupported:           14 / 48
Not assessable:         0 / 48

Strict support:        45.8%
Lenient support:       70.8%
Unsupported:           29.2%
```

---

## 5. Claim grounding

Each generated claim is evaluated over all reviewed citations associated with that claim.

Results over 33 claims:

```text
Directly supported:      63.6%
Partially supported only:18.2%
Unsupported only:        18.2%
Over-cited:               21.2%
```

This metric answers:

> Is the claim actually supported by the evidence the model cited?

---

## 6. Answer relevance

Claims are independently reviewed for whether they materially answer the user's question.

Results:

```text
Relevant:            63.6%
Partially relevant:  24.2%
Irrelevant:          12.1%
```

This metric is independent from grounding.

A claim can be:

```text
supported but irrelevant
unsupported but relevant
supported and relevant
unsupported and irrelevant
```

---

## 7. Strict combined metric

The strictest current metric requires a claim to be:

```text
directly grounded
AND
directly relevant
```

Result:

```text
14 / 33 claims
42.4%
```

This is a useful summary of the remaining generation-quality gap.

---

## 8. Latency

Final end-to-end benchmark averages:

```text
Retrieval:   0.304 s
Generation: 19.011 s
Total:      19.316 s
```

Generation dominates local latency.

Warm interactive runs can be substantially faster, but benchmark averages should be used for reporting rather than selected individual runs.

---

## 9. Failure analysis

Manual review tracks recurring error modes, including:

```text
scope drift between similar provisions
normative strengthening
omitted qualifications or exceptions
incorrect generated cross-references
distorted glossary definitions
heading-only citations
irrelevant over-citation
answer-relevance drift
```

Failure analysis is treated as a first-class evaluation output rather than only reporting aggregate metrics.

---

## Future evaluation work

Useful extensions include:

- larger golden retrieval sets
- more building classes and NCC sections
- state variation coverage
- adversarial queries
- unanswerable-query evaluation
- explicit abstention benchmarks
- citation entailment models
- claim decomposition evaluation
- comparison across local language models
- regression testing over benchmark releases
- human evaluation by NCC domain experts
