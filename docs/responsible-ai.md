# Responsible AI

## Intended use

This project is intended as:

- a technical demonstration of grounded Graph-RAG
- a navigation aid for NCC 2025 Volume One
- a research platform for retrieval and grounding evaluation
- a portfolio project demonstrating production-oriented AI engineering

The system is designed to make retrieved NCC evidence visible so users can inspect the basis of an answer.

## Not intended for

The system is not intended to provide:

- building approval
- compliance certification
- engineering certification
- legal advice
- professional building advice
- authoritative interpretation of the National Construction Code

Users should consult the official NCC and qualified professionals when making compliance, design or safety decisions.

---

## Grounding safeguards

### Evidence-only prompting

Generation receives a bounded set of NCC evidence records and is instructed to answer from that evidence.

### Explicit evidence identifiers

Evidence is labelled:

```text
[E1]
[E2]
[E3]
...
```

Generated claims can therefore refer to exact supplied records.

### Citation validation

Generated evidence IDs are checked against the supplied context.

Unknown or malformed citations can cause an answer to be blocked.

### Abstention

The system supports explicit abstention using:

```text
INSUFFICIENT_EVIDENCE:
```

### Deterministic policy

Grounding policy runs outside the language model.

The model cannot directly decide that its own citations are valid.

### Evidence visibility

The UI exposes:

- cited evidence
- canonical citation paths
- retrieval origins
- complete graph context

This makes model output inspectable rather than opaque.

---

## Evaluation findings

Evaluation identified that valid citation syntax is not equivalent to semantic correctness.

On the manually reviewed generation benchmark:

```text
Strict citation support:              45.8%
Lenient citation support:             70.8%
Direct claim grounding:               63.6%
Direct claim relevance:               63.6%
Strict grounded + relevant claims:    42.4%
```

These results are deliberately documented.

The system should therefore not be described as universally accurate or fully grounded.

---

## Known failure modes

Observed failure modes include:

```text
scope drift
normative strengthening
omitted exceptions
incorrect cross-references
distorted definitions
heading-only citations
irrelevant over-citation
answer-relevance drift
```

An answer may therefore:

- cite a real NCC record but use it too broadly
- strengthen source wording from descriptive to mandatory
- omit an important condition
- cite additional evidence that is unnecessary
- combine correct evidence into an unsupported conclusion

---

## Retrieval caveat

The labelled Graph-RAG benchmark achieved full primary and support context recall on 10 manually labelled queries.

This means the production retrieval configuration recovered all labelled records in that benchmark.

It does not establish:

- universal NCC retrieval recall
- complete legal interpretation
- answer correctness
- semantic citation faithfulness

---

## Local model

The default production configuration uses:

```text
gemma3:4b
```

through local Ollama.

This keeps the default demonstration independent from paid external generation services.

An optional OpenAI model adapter exists in the repository. If an external model provider is configured, users are responsible for understanding that provider's data handling and privacy terms.

---

## Data handling

The application does not require user accounts.

The current local demo:

- runs the NCC pipeline locally
- communicates between Streamlit and FastAPI over local HTTP by default
- does not implement persistent conversation storage
- does not intentionally collect personal information

Production deployment would require additional work around authentication, logging, privacy, security and operational monitoring.

---

## Human verification

For consequential NCC decisions, users should:

1. inspect the cited evidence;
2. verify relevant provisions in the official NCC;
3. check applicable variations, exceptions and referenced standards;
4. seek appropriately qualified professional advice.

The system is best treated as an evidence-navigation assistant, not an authority.
