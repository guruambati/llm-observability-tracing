# LLM Observability & Tracing

![CI](https://github.com/guruambati/llm-observability-tracing/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11-blue)
![Type](https://img.shields.io/badge/type-Advanced%20AI%20QA-red)

A **LangSmith / Langfuse-style observability framework** for LLM pipelines.
Captures execution traces as span trees, then analyses them to find latency
bottlenecks, track token cost, and diagnose the root cause of hallucinations.

> **Why this is senior/staff level:** Debugging a bad LLM response in production
> requires tracing — you need to see which retrieved chunk caused the hallucination
> and where the latency went. This is the skill that separates someone who can
> ship an LLM app from someone who can operate one at scale.

## What It Does

| Capability | Question It Answers |
|-----------|--------------------|
| Span tracing | What steps did this pipeline execute, and how long did each take? |
| Latency breakdown | Was the slow response caused by retrieval or generation? |
| Hallucination root cause | Which retrieved chunk failed to support the answer? |
| Cost tracking | What does this trace cost? What's the monthly projection at 1M calls? |
| Model cost comparison | How much would the same workload cost on GPT-4o vs Claude vs Gemini? |

## Architecture

```mermaid
flowchart TD
    A[LLM Pipeline] --> B[Tracer]
    B --> C[Span: Retrieval]
    B --> D[Span: LLM Generation]
    B --> E[Span: Tool Call]
    C & D & E --> F[Trace\nspan tree]
    F --> G[TraceAnalyzer]
    F --> H[CostTracker]
    G --> I[Latency Breakdown]
    G --> J[Bottleneck Detection]
    G --> K[Hallucination Root Cause]
    H --> L[Cost per Trace]
    H --> M[Monthly Projection]
    H --> N[Model Comparison]
```

## Quick Example

```python
from src.tracing.tracer import Tracer, SpanType
from src.analysis.trace_analyzer import TraceAnalyzer
from src.cost.cost_tracker import CostTracker

tracer = Tracer()
tracer.start_trace("rag_query")

with tracer.span("retrieval", SpanType.RETRIEVAL) as span:
    span.outputs = {"chunks": retrieved_chunks}

with tracer.span("generation", SpanType.LLM) as span:
    span.prompt_tokens     = 150
    span.completion_tokens = 80
    span.outputs = {"answer": answer}

trace = tracer.finish_trace()

# Analyse
analyzer = TraceAnalyzer(trace)
print(analyzer.latency_breakdown())        # retrieval: 80%, llm: 20%
print(analyzer.hallucination_root_cause()) # which chunk failed to support answer

# Cost
cost = CostTracker().cost_for_trace(trace, model="gpt-4o")
print(f"This trace cost ${cost.total_cost:.6f}")
```

## Setup

```bash
pip install -r requirements.txt
pytest
```
