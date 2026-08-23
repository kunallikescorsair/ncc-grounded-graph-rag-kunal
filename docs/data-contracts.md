# Data Contracts

The project uses Pydantic models as explicit boundaries between ingestion, retrieval, generation and application layers.

## Canonical evidence

The central source representation is `EvidenceRecord`.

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

### Important invariants

- `record_id` identifies one canonical NCC record.
- `source_order` preserves deterministic ordering from the XML source.
- `source_xpath` enables traceability back to XML.
- `citation` contains a human-readable NCC source path.
- `parent_record_id` preserves document hierarchy.
- `references` stores relationships that can become graph edges.
- duplicate canonical record IDs are rejected by integrity validation.

---

## Graph context origin

`GraphContextOrigin` describes why one NCC record appears in retrieved graph context.

Important fields:

```text
source
seed_record_id
seed_rank
seed_score
graph_distance
```

Supported origins include:

```text
vector_seed
parent
child
sibling
reference
```

A record may have multiple origins.

For example, one record can be both a vector seed and a sibling reached from another seed.

---

## Graph context evidence

`GraphContextEvidence` contains the evidence exposed by retrieval.

Important fields:

```text
record_id
record_type
source_order
sptc
title
citation
text
origins
```

---

## Graph context response

`GraphContextSearchResponse` represents one complete retrieval result.

Important fields:

```text
query
seed_k
context_limit
seed_count
context_count
evidence
```

Important invariants:

- returned query must match the requested query
- `context_count` must equal `len(evidence)`
- evidence records must not be duplicated

---

## Grounded evidence

Before generation, graph evidence is converted into `GroundedEvidenceItem`.

A deterministic request-local ID is assigned:

```text
E1
E2
E3
...
```

Each grounded evidence item keeps:

```text
evidence_id
record_id
record_type
source_order
sptc
title
citation
text
origins
```

---

## Grounded context

`GroundedContextPacket` contains:

```text
query
evidence_count
evidence
```

The order of evidence defines the meaning of each `[E#]` citation for that generation request.

---

## Generation result

`GroundedGenerationResult` represents raw language-model output.

Important fields:

```text
query
model_name
evidence_count
evidence_ids
answer_text
```

Generation does not itself decide whether an answer is acceptable.

---

## Citation validation

`CitationValidationReport` contains:

```text
is_valid
citation_count
cited_evidence_ids
invalid_evidence_ids
malformed_citations
citations
```

Each successfully resolved citation contains:

```text
evidence_id
record_id
citation
```

This provides a deterministic mapping from generated `[E#]` references back to canonical NCC records.

---

## Grounding policy

`GroundingPolicyReport` contains:

```text
decision
is_acceptable
is_abstention
reason
citation_validation
```

Supported decisions:

```text
accepted
abstained
blocked
```

---

## Application response

`NCCQAResponse` is the stable contract exposed to FastAPI and the UI.

Fields include:

```text
question
model_name
status
answer_text
policy_reason
cited_evidence_ids
cited_evidence
evidence
seed_k
context_limit
seed_count
context_count
retrieval_seconds
generation_seconds
total_seconds
```

The response intentionally exposes both:

```text
cited_evidence
```

and:

```text
evidence
```

because these answer different questions:

- `cited_evidence`: which supplied records the language model cited
- `evidence`: which records were actually supplied to generation

This distinction is useful for debugging over-citation, omitted evidence and retrieval behaviour.
