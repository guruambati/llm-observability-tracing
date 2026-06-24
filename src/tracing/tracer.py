"""
tracer.py
=========
LangSmith / Langfuse-style trace capture for LLM pipelines.

A Trace is a tree of Spans. Each Span records:
  - timing (start, end, duration)
  - inputs / outputs
  - token counts and cost
  - metadata and tags
  - parent/child relationships

This lets you answer questions like:
  "Which retrieval step caused the slow response?"
  "Which retrieved chunk led to the hallucination?"
  "What fraction of latency was retrieval vs generation?"
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class SpanType(Enum):
    CHAIN     = "chain"        # top-level orchestration
    RETRIEVAL = "retrieval"    # vector DB lookup
    LLM       = "llm"          # model generation
    TOOL      = "tool"         # tool / function call
    EMBEDDING = "embedding"    # embedding generation
    RERANK    = "rerank"       # reranking step


@dataclass
class Span:
    span_id:     str
    name:        str
    span_type:   SpanType
    parent_id:   str | None = None
    start_time:  float = 0.0
    end_time:    float = 0.0
    inputs:      dict = field(default_factory=dict)
    outputs:     dict = field(default_factory=dict)
    metadata:    dict = field(default_factory=dict)
    tags:        list[str] = field(default_factory=list)
    prompt_tokens:     int = 0
    completion_tokens: int = 0
    error:       str | None = None

    @property
    def duration_ms(self) -> float:
        if self.end_time and self.start_time:
            return round((self.end_time - self.start_time) * 1000, 3)
        return 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def is_error(self) -> bool:
        return self.error is not None


class Trace:
    """
    A complete trace of an LLM pipeline execution — a tree of spans.
    """

    def __init__(self, name: str, trace_id: str | None = None):
        self.trace_id   = trace_id or f"trace-{uuid.uuid4().hex[:12]}"
        self.name       = name
        self.spans:     list[Span] = []
        self._start     = time.time()
        self._end:      float | None = None
        self.metadata:  dict = {}

    def add_span(self, span: Span) -> None:
        self.spans.append(span)

    def finish(self) -> None:
        self._end = time.time()

    # ── Queries ───────────────────────────────────────────────

    @property
    def total_duration_ms(self) -> float:
        end = self._end or time.time()
        return round((end - self._start) * 1000, 3)

    @property
    def total_tokens(self) -> int:
        return sum(s.total_tokens for s in self.spans)

    @property
    def span_count(self) -> int:
        return len(self.spans)

    @property
    def has_errors(self) -> bool:
        return any(s.is_error for s in self.spans)

    def spans_by_type(self, span_type: SpanType) -> list[Span]:
        return [s for s in self.spans if s.span_type == span_type]

    def get_span(self, span_id: str) -> Span | None:
        return next((s for s in self.spans if s.span_id == span_id), None)

    def children_of(self, span_id: str) -> list[Span]:
        return [s for s in self.spans if s.parent_id == span_id]

    def root_spans(self) -> list[Span]:
        return [s for s in self.spans if s.parent_id is None]

    def to_dict(self) -> dict:
        return {
            "trace_id":         self.trace_id,
            "name":             self.name,
            "total_duration_ms": self.total_duration_ms,
            "total_tokens":     self.total_tokens,
            "span_count":       self.span_count,
            "has_errors":       self.has_errors,
            "metadata":         self.metadata,
            "spans": [
                {
                    "span_id":     s.span_id,
                    "name":        s.name,
                    "type":        s.span_type.value,
                    "parent_id":   s.parent_id,
                    "duration_ms": s.duration_ms,
                    "tokens":      s.total_tokens,
                    "error":       s.error,
                    "tags":        s.tags,
                }
                for s in self.spans
            ],
        }


class Tracer:
    """
    Creates and manages spans within a trace.

    Usage:
        tracer = Tracer()
        trace  = tracer.start_trace("rag_query")

        with tracer.span("retrieval", SpanType.RETRIEVAL) as span:
            span.outputs = {"chunks": retrieved_chunks}

        with tracer.span("generation", SpanType.LLM) as span:
            span.prompt_tokens     = 150
            span.completion_tokens = 80
            span.outputs = {"answer": answer}

        trace = tracer.finish_trace()
    """

    def __init__(self):
        self._trace:        Trace | None = None
        self._current_parent: str | None = None

    def start_trace(self, name: str) -> Trace:
        self._trace = Trace(name)
        return self._trace

    def span(self, name: str, span_type: SpanType,
             parent_id: str | None = None) -> "_SpanContext":
        if self._trace is None:
            raise RuntimeError("No active trace. Call start_trace() first.")
        return _SpanContext(self, name, span_type,
                            parent_id or self._current_parent)

    def finish_trace(self) -> Trace:
        if self._trace is None:
            raise RuntimeError("No active trace to finish.")
        self._trace.finish()
        trace = self._trace
        self._trace = None
        return trace

    @property
    def current_trace(self) -> Trace | None:
        return self._trace


class _SpanContext:
    """Context manager for a span — handles timing automatically."""

    def __init__(self, tracer: Tracer, name: str,
                 span_type: SpanType, parent_id: str | None):
        self._tracer = tracer
        self._span   = Span(
            span_id    = f"span-{uuid.uuid4().hex[:10]}",
            name       = name,
            span_type  = span_type,
            parent_id  = parent_id,
        )

    def __enter__(self) -> Span:
        self._span.start_time = time.time()
        return self._span

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self._span.end_time = time.time()
        if exc_type is not None:
            self._span.error = f"{exc_type.__name__}: {exc_val}"
        if self._tracer.current_trace:
            self._tracer.current_trace.add_span(self._span)
        return False   # don't suppress exceptions
