# Evaluation

The project evaluates retrieval and grounded generation as separate stages.

This is intentional: retrieving the correct NCC evidence does not guarantee
that a language model will use that evidence correctly.

## Golden retrieval sets

The manually labelled retrieval datasets live under:

    evaluation/golden/

Important files include:

    retrieval_queries.yaml
    graph_context_queries.yaml

The final Graph-RAG benchmark contains 10 manually labelled queries with
primary and supporting NCC records.

## Manual generation reviews

Human review artifacts live under:

    evaluation/reviews/

Important review datasets include:

    grounded_qa_gemma3_4b_review.jsonl
    grounded_qa_gemma3_4b_relevance_review.jsonl

The reviewed generation benchmark contains:

    10 grounded-QA queries
    33 cited claims
    48 claim-citation review pairs

## Evaluation layers

The repository evaluates:

### Retrieval

Metrics include:

    Recall@1
    Recall@3
    Recall@5
    MRR
    primary context recall
    support context recall

### Citation structure

Checks whether generated `[E#]` citations:

    use valid syntax
    resolve to supplied evidence
    avoid malformed or unknown evidence IDs

### Citation faithfulness

Human review determines whether a cited NCC record:

    supports
    partially supports
    does not support

the claim associated with that citation.

### Claim grounding

Each generated claim is evaluated over all citations associated with it.

### Answer relevance

Claims are separately reviewed for whether they materially answer the user's
question.

## Consolidated benchmark

Final reviewed results include:

    Primary context recall:             1.000
    Support context recall:             1.000

    Citation strict support:            45.8%
    Citation lenient support:           70.8%
    Unsupported citation rate:          29.2%

    Direct claim grounding:             63.6%
    Partially supported only:           18.2%
    Unsupported only:                   18.2%
    Over-cited claims:                  21.2%

    Direct claim relevance:             63.6%
    Partially relevant:                 24.2%
    Irrelevant:                         12.1%

    Directly grounded + relevant:       42.4%

These results are based on a small manually reviewed benchmark and should not
be interpreted as universal NCC accuracy.

## Evaluation scripts

Relevant scripts include:

    scripts/evaluate_retrieval.py
    scripts/evaluate_graph_context.py
    scripts/evaluate_graph_context_budgets.py
    scripts/evaluate_query_aware_graph_context.py
    scripts/evaluate_grounded_qa.py
    scripts/evaluate_citation_review.py
    scripts/evaluate_claim_grounding.py
    scripts/evaluate_claim_relevance.py
    scripts/build_benchmark_summary.py

Generated benchmark reports are written under:

    artifacts/reports/

and are intentionally excluded from Git.

## Principle

The project deliberately distinguishes:

    retrieval success
            ≠
    citation validity
            ≠
    semantic grounding
            ≠
    answer relevance

This separation is central to the evaluation design.
