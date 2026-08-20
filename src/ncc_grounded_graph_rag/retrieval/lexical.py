"""Deterministic BM25 lexical retrieval for canonical NCC evidence."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from ncc_grounded_graph_rag.schemas.evidence import (
    EvidenceRecord,
)
from ncc_grounded_graph_rag.schemas.retrieval import (
    LexicalSearchResponse,
    RetrievalResult,
)

_TOKEN_PATTERN = re.compile(
    r"[A-Za-z0-9]+",
)


def tokenize(text: str) -> list[str]:
    """Tokenize text deterministically for lexical retrieval."""
    return [match.group(0).lower() for match in _TOKEN_PATTERN.finditer(text)]


def _unique_preserving_order(
    values: list[str],
) -> list[str]:
    """Remove duplicates while preserving original order."""
    seen: set[str] = set()
    output: list[str] = []

    for value in values:
        if value in seen:
            continue

        seen.add(value)
        output.append(value)

    return output


def build_search_text(
    record: EvidenceRecord,
) -> str:
    """Build searchable text from owned evidence and metadata."""
    values: list[str] = []

    metadata_values = (
        record.sptc,
        record.number,
        record.title,
        record.state,
        record.building,
        record.climate,
        record.category,
    )

    for value in metadata_values:
        if value:
            values.append(value)

    if record.text:
        values.append(record.text)

    for row in record.table_rows:
        values.extend(cell for cell in row if cell)

    return " ".join(values)


@dataclass(frozen=True)
class _IndexedDocument:
    """Internal token representation of one canonical record."""

    record: EvidenceRecord
    tokens: tuple[str, ...]
    term_frequencies: Counter[str]

    @property
    def length(self) -> int:
        """Return token count for the indexed document."""
        return len(self.tokens)


class BM25LexicalRetriever:
    """Deterministic BM25 retriever over canonical NCC records."""

    def __init__(
        self,
        records: list[EvidenceRecord],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        """Build an in-memory BM25 index."""
        if k1 <= 0:
            raise ValueError("k1 must be greater than 0")

        if not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1")

        self._k1 = k1
        self._b = b

        self._documents = [self._index_record(record) for record in records]

        self._document_count = len(self._documents)

        total_length = sum(document.length for document in self._documents)

        self._average_document_length = (
            total_length / self._document_count if self._document_count else 0.0
        )

        self._document_frequencies = self._build_document_frequencies()

    @property
    def document_count(self) -> int:
        """Return number of canonical records in the index."""
        return self._document_count

    @property
    def average_document_length(self) -> float:
        """Return mean token length of indexed records."""
        return self._average_document_length

    @staticmethod
    def _index_record(
        record: EvidenceRecord,
    ) -> _IndexedDocument:
        """Convert one evidence record into BM25 tokens."""
        tokens = tuple(tokenize(build_search_text(record)))

        return _IndexedDocument(
            record=record,
            tokens=tokens,
            term_frequencies=Counter(tokens),
        )

    def _build_document_frequencies(
        self,
    ) -> Counter[str]:
        """Count how many indexed documents contain each term."""
        frequencies: Counter[str] = Counter()

        for document in self._documents:
            frequencies.update(set(document.tokens))

        return frequencies

    def _inverse_document_frequency(
        self,
        term: str,
    ) -> float:
        """Calculate positive BM25 inverse document frequency."""
        document_frequency = self._document_frequencies.get(
            term,
            0,
        )

        if document_frequency == 0 or self._document_count == 0:
            return 0.0

        numerator = self._document_count - document_frequency + 0.5

        denominator = document_frequency + 0.5

        return math.log(1.0 + numerator / denominator)

    def _score_document(
        self,
        document: _IndexedDocument,
        query_terms: list[str],
    ) -> float:
        """Calculate BM25 score for one indexed document."""
        if not query_terms or document.length == 0 or self._document_count == 0:
            return 0.0

        average_length = self._average_document_length

        if average_length == 0:
            return 0.0

        length_normalization = 1.0 - self._b + self._b * (document.length / average_length)

        score = 0.0

        for term in query_terms:
            term_frequency = document.term_frequencies.get(
                term,
                0,
            )

            if term_frequency == 0:
                continue

            inverse_document_frequency = self._inverse_document_frequency(term)

            numerator = term_frequency * (self._k1 + 1.0)

            denominator = term_frequency + self._k1 * length_normalization

            score += inverse_document_frequency * numerator / denominator

        return score

    def search(
        self,
        query: str,
        top_k: int = 10,
    ) -> LexicalSearchResponse:
        """Rank canonical evidence records using BM25."""
        if top_k < 1:
            raise ValueError("top_k must be greater than or equal to 1")

        query_terms = _unique_preserving_order(tokenize(query))

        if not query_terms:
            return LexicalSearchResponse(
                query=query,
                normalized_query_terms=[],
                top_k=top_k,
                result_count=0,
                results=[],
            )

        scored_documents: list[
            tuple[
                float,
                _IndexedDocument,
                list[str],
            ]
        ] = []

        for document in self._documents:
            score = self._score_document(
                document,
                query_terms,
            )

            if score <= 0:
                continue

            matched_terms = [
                term
                for term in query_terms
                if (
                    document.term_frequencies.get(
                        term,
                        0,
                    )
                    > 0
                )
            ]

            scored_documents.append(
                (
                    score,
                    document,
                    matched_terms,
                )
            )

        scored_documents.sort(
            key=lambda item: (
                -item[0],
                item[1].record.source_order,
                item[1].record.record_id,
            )
        )

        selected = scored_documents[:top_k]

        results = [
            RetrievalResult(
                rank=rank,
                record_id=document.record.record_id,
                source_id=document.record.source_id,
                record_type=(document.record.record_type),
                source_order=(document.record.source_order),
                score=score,
                sptc=document.record.sptc,
                title=document.record.title,
                citation=document.record.citation,
                text=document.record.text,
                matched_terms=matched_terms,
            )
            for rank, (
                score,
                document,
                matched_terms,
            ) in enumerate(
                selected,
                start=1,
            )
        ]

        return LexicalSearchResponse(
            query=query,
            normalized_query_terms=query_terms,
            top_k=top_k,
            result_count=len(results),
            results=results,
        )
