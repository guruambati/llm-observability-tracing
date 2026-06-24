"""conftest.py — fixtures for observability tracing tests."""

import time
import pytest
from src.tracing.tracer import Tracer, Trace, Span, SpanType
from src.analysis.trace_analyzer import TraceAnalyzer
from src.cost.cost_tracker import CostTracker


@pytest.fixture
def tracer():
    return Tracer()

@pytest.fixture
def cost_tracker():
    return CostTracker()


@pytest.fixture
def rag_trace(tracer):
    """A realistic RAG trace: retrieval + generation."""
    tracer.start_trace("rag_query")

    with tracer.span("vector_search", SpanType.RETRIEVAL) as span:
        time.sleep(0.005)
        span.outputs = {"chunks": [
            "Python was created by Guido van Rossum in 1991.",
            "Python emphasises code readability.",
        ]}

    with tracer.span("generate_answer", SpanType.LLM) as span:
        time.sleep(0.002)
        span.prompt_tokens     = 150
        span.completion_tokens = 40
        span.outputs = {"answer": "Python was created by Guido van Rossum in 1991."}

    return tracer.finish_trace()


@pytest.fixture
def hallucination_trace(tracer):
    """A trace where the answer is NOT supported by retrieved chunks."""
    tracer.start_trace("rag_query_hallucinated")

    with tracer.span("vector_search", SpanType.RETRIEVAL) as span:
        span.outputs = {"chunks": [
            "Mars is the fourth planet from the Sun.",
        ]}

    with tracer.span("generate_answer", SpanType.LLM) as span:
        span.prompt_tokens     = 100
        span.completion_tokens = 30
        span.outputs = {"answer": "Mars has a population of 3.2 million people living in cities."}

    return tracer.finish_trace()
