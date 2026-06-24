"""
trace_analyzer.py
=================
Analyses traces to surface performance bottlenecks, errors,
and the root cause of quality issues.

Key capabilities:
  latency_breakdown()      : where did the time go? (retrieval vs generation)
  find_bottleneck()        : the single slowest span
  hallucination_root_cause(): which retrieved chunk failed to support the answer
  token_breakdown()        : token usage by span type
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.tracing.tracer import Trace, Span, SpanType


@dataclass
class LatencyBreakdown:
    total_ms:        float
    by_type:         dict[str, float]
    by_type_pct:     dict[str, float]
    slowest_span:    str
    slowest_ms:      float


@dataclass
class HallucinationDiagnosis:
    answer:              str
    retrieved_chunks:    list[str]
    supported_sentences: list[str]
    unsupported_sentences: list[str]
    hallucination_rate:  float
    likely_cause:        str


class TraceAnalyzer:

    def __init__(self, trace: Trace):
        self._trace = trace

    # ── Latency analysis ──────────────────────────────────────

    def latency_breakdown(self) -> LatencyBreakdown:
        """Break down where time was spent across span types."""
        by_type: dict[str, float] = {}
        for span in self._trace.spans:
            key = span.span_type.value
            by_type[key] = by_type.get(key, 0.0) + span.duration_ms

        total = sum(by_type.values()) or 1.0
        by_pct = {k: round(v / total * 100, 2) for k, v in by_type.items()}

        slowest = max(self._trace.spans,
                      key=lambda s: s.duration_ms,
                      default=None)

        return LatencyBreakdown(
            total_ms     = round(sum(by_type.values()), 3),
            by_type      = {k: round(v, 3) for k, v in by_type.items()},
            by_type_pct  = by_pct,
            slowest_span = slowest.name if slowest else "none",
            slowest_ms   = slowest.duration_ms if slowest else 0.0,
        )

    def find_bottleneck(self) -> Span | None:
        """Return the single slowest span in the trace."""
        if not self._trace.spans:
            return None
        return max(self._trace.spans, key=lambda s: s.duration_ms)

    # ── Token / cost analysis ─────────────────────────────────

    def token_breakdown(self) -> dict[str, int]:
        """Total tokens grouped by span type."""
        breakdown: dict[str, int] = {}
        for span in self._trace.spans:
            key = span.span_type.value
            breakdown[key] = breakdown.get(key, 0) + span.total_tokens
        return breakdown

    # ── Error analysis ────────────────────────────────────────

    def error_spans(self) -> list[Span]:
        return [s for s in self._trace.spans if s.is_error]

    # ── Hallucination root cause ──────────────────────────────

    def hallucination_root_cause(self) -> HallucinationDiagnosis | None:
        """
        Find which retrieved chunks failed to support the generated answer.

        Looks for an LLM span (the answer) and retrieval spans (the chunks),
        then checks sentence-level grounding.
        """
        llm_spans       = self._trace.spans_by_type(SpanType.LLM)
        retrieval_spans = self._trace.spans_by_type(SpanType.RETRIEVAL)

        if not llm_spans or not retrieval_spans:
            return None

        answer = llm_spans[-1].outputs.get("answer", "")
        chunks = []
        for rs in retrieval_spans:
            chunks.extend(rs.outputs.get("chunks", []))

        if not answer or not chunks:
            return None

        context_text = " ".join(str(c) for c in chunks).lower()
        sentences    = self._split_sentences(answer)

        supported, unsupported = [], []
        for sent in sentences:
            if self._is_grounded(sent, context_text):
                supported.append(sent)
            else:
                unsupported.append(sent)

        rate = len(unsupported) / len(sentences) if sentences else 0.0

        if rate == 0:
            cause = "No hallucination — all sentences grounded in context"
        elif rate < 0.3:
            cause = "Minor hallucination — model added small unsupported details"
        elif not chunks:
            cause = "Retrieval failure — no chunks were retrieved"
        else:
            cause = ("Significant hallucination — retrieved chunks did not "
                     "contain the information the model claimed")

        return HallucinationDiagnosis(
            answer                = answer,
            retrieved_chunks      = [str(c) for c in chunks],
            supported_sentences   = supported,
            unsupported_sentences = unsupported,
            hallucination_rate    = round(rate, 4),
            likely_cause          = cause,
        )

    # ── Helpers ───────────────────────────────────────────────

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        return [s for s in sentences if s.strip()]

    @staticmethod
    def _is_grounded(sentence: str, context: str,
                     threshold: float = 0.5) -> bool:
        words = set(re.findall(r'\b[a-z0-9]+\b', sentence.lower()))
        stop  = {"the", "a", "an", "is", "are", "was", "were", "of",
                 "to", "in", "and", "or", "that", "this", "it", "for"}
        content = words - stop
        if not content:
            return True
        ctx_words = set(re.findall(r'\b[a-z0-9]+\b', context))
        overlap   = len(content & ctx_words) / len(content)
        return overlap >= threshold
