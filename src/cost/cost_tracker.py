"""
cost_tracker.py
===============
Tracks token cost across traces using configurable per-model pricing.

Production LLM apps need cost observability — a single inefficient prompt
template can cost thousands per month at scale. This tracker computes cost
per trace, per span, and aggregated across many traces.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.tracing.tracer import Trace, SpanType


# ── Pricing (USD per 1M tokens) — approximate public 2024/2025 rates ──

PRICING = {
    "gpt-4o":          {"input": 2.50,  "output": 10.00},
    "gpt-4o-mini":     {"input": 0.15,  "output": 0.60},
    "gpt-4-turbo":     {"input": 10.00, "output": 30.00},
    "claude-3-5-sonnet": {"input": 3.00, "output": 15.00},
    "claude-3-haiku":  {"input": 0.25,  "output": 1.25},
    "gemini-1.5-pro":  {"input": 1.25,  "output": 5.00},
    "mock-model":      {"input": 0.00,  "output": 0.00},
}


@dataclass
class CostBreakdown:
    model:         str
    prompt_tokens: int
    completion_tokens: int
    input_cost:    float
    output_cost:   float
    total_cost:    float

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class CostTracker:

    def __init__(self, pricing: dict | None = None):
        self._pricing = pricing or PRICING

    def cost_for_tokens(self, model: str,
                         prompt_tokens: int,
                         completion_tokens: int) -> CostBreakdown:
        """Compute cost for a given token count and model."""
        rates = self._pricing.get(model, {"input": 0.0, "output": 0.0})

        input_cost  = (prompt_tokens     / 1_000_000) * rates["input"]
        output_cost = (completion_tokens / 1_000_000) * rates["output"]

        return CostBreakdown(
            model             = model,
            prompt_tokens     = prompt_tokens,
            completion_tokens = completion_tokens,
            input_cost        = round(input_cost, 8),
            output_cost       = round(output_cost, 8),
            total_cost        = round(input_cost + output_cost, 8),
        )

    def cost_for_trace(self, trace: Trace,
                       model: str = "gpt-4o-mini") -> CostBreakdown:
        """Aggregate cost across all LLM spans in a trace."""
        prompt_tokens     = 0
        completion_tokens = 0

        for span in trace.spans:
            if span.span_type in (SpanType.LLM, SpanType.EMBEDDING):
                # model may be overridden per span via metadata
                prompt_tokens     += span.prompt_tokens
                completion_tokens += span.completion_tokens

        return self.cost_for_tokens(model, prompt_tokens, completion_tokens)

    def cost_for_many(self, traces: list[Trace],
                      model: str = "gpt-4o-mini") -> dict:
        """Aggregate cost across many traces — for monthly projections."""
        total_cost   = 0.0
        total_tokens = 0

        for trace in traces:
            cb = self.cost_for_trace(trace, model)
            total_cost   += cb.total_cost
            total_tokens += cb.total_tokens

        n = len(traces) or 1
        avg_cost = total_cost / n

        return {
            "model":              model,
            "trace_count":        len(traces),
            "total_cost_usd":     round(total_cost, 6),
            "total_tokens":       total_tokens,
            "avg_cost_per_trace": round(avg_cost, 8),
            "projected_1k_traces":  round(avg_cost * 1_000, 4),
            "projected_1m_traces":  round(avg_cost * 1_000_000, 2),
        }

    def compare_models(self, prompt_tokens: int,
                       completion_tokens: int) -> list[CostBreakdown]:
        """Compare the cost of the same workload across all known models."""
        results = [
            self.cost_for_tokens(model, prompt_tokens, completion_tokens)
            for model in self._pricing
            if model != "mock-model"
        ]
        return sorted(results, key=lambda c: c.total_cost)
