"""test_tracer.py + test_analyzer.py + test_cost.py — 32 tests."""

import time
import json
import pytest
from src.tracing.tracer import Tracer, Trace, Span, SpanType
from src.analysis.trace_analyzer import TraceAnalyzer
from src.cost.cost_tracker import CostTracker, PRICING


# ── Tracer (11 tests) ─────────────────────────────────────────

class TestTracer:

    def test_start_trace_returns_trace(self, tracer):
        trace = tracer.start_trace("test")
        assert isinstance(trace, Trace)

    def test_trace_has_id(self, tracer):
        trace = tracer.start_trace("test")
        assert trace.trace_id.startswith("trace-")

    def test_span_added_to_trace(self, tracer):
        tracer.start_trace("test")
        with tracer.span("step1", SpanType.LLM) as span:
            span.prompt_tokens = 10
        trace = tracer.finish_trace()
        assert trace.span_count == 1

    def test_span_records_duration(self, tracer):
        tracer.start_trace("test")
        with tracer.span("slow", SpanType.RETRIEVAL) as span:
            time.sleep(0.005)
        trace = tracer.finish_trace()
        assert trace.spans[0].duration_ms > 0

    def test_span_tokens_recorded(self, tracer):
        tracer.start_trace("test")
        with tracer.span("gen", SpanType.LLM) as span:
            span.prompt_tokens     = 100
            span.completion_tokens = 50
        trace = tracer.finish_trace()
        assert trace.spans[0].total_tokens == 150

    def test_trace_total_tokens(self, rag_trace):
        assert rag_trace.total_tokens == 190

    def test_spans_by_type(self, rag_trace):
        llm_spans = rag_trace.spans_by_type(SpanType.LLM)
        assert len(llm_spans) == 1

    def test_span_error_captured(self, tracer):
        tracer.start_trace("test")
        try:
            with tracer.span("failing", SpanType.TOOL) as span:
                raise ValueError("tool failed")
        except ValueError:
            pass
        trace = tracer.finish_trace()
        assert trace.has_errors
        assert trace.spans[0].is_error

    def test_finish_without_start_raises(self):
        t = Tracer()
        with pytest.raises(RuntimeError):
            t.finish_trace()

    def test_trace_to_dict(self, rag_trace):
        d = rag_trace.to_dict()
        assert "trace_id" in d
        assert "spans" in d
        assert len(d["spans"]) == 2

    def test_total_duration_positive(self, rag_trace):
        assert rag_trace.total_duration_ms > 0


# ── Analyzer (11 tests) ───────────────────────────────────────

class TestTraceAnalyzer:

    def test_latency_breakdown_total(self, rag_trace):
        analyzer = TraceAnalyzer(rag_trace)
        bd       = analyzer.latency_breakdown()
        assert bd.total_ms > 0

    def test_latency_breakdown_by_type(self, rag_trace):
        analyzer = TraceAnalyzer(rag_trace)
        bd       = analyzer.latency_breakdown()
        assert "retrieval" in bd.by_type
        assert "llm" in bd.by_type

    def test_latency_pct_sums_to_100(self, rag_trace):
        analyzer = TraceAnalyzer(rag_trace)
        bd       = analyzer.latency_breakdown()
        total_pct = sum(bd.by_type_pct.values())
        assert abs(total_pct - 100.0) < 1.0

    def test_find_bottleneck(self, rag_trace):
        analyzer   = TraceAnalyzer(rag_trace)
        bottleneck = analyzer.find_bottleneck()
        assert bottleneck is not None

    def test_retrieval_is_bottleneck(self, rag_trace):
        # retrieval sleeps 5ms, generation sleeps 2ms
        analyzer   = TraceAnalyzer(rag_trace)
        bottleneck = analyzer.find_bottleneck()
        assert bottleneck.span_type == SpanType.RETRIEVAL

    def test_token_breakdown(self, rag_trace):
        analyzer = TraceAnalyzer(rag_trace)
        tokens   = analyzer.token_breakdown()
        assert tokens.get("llm", 0) == 190

    def test_no_errors_in_clean_trace(self, rag_trace):
        analyzer = TraceAnalyzer(rag_trace)
        assert len(analyzer.error_spans()) == 0

    def test_hallucination_detected(self, hallucination_trace):
        analyzer  = TraceAnalyzer(hallucination_trace)
        diagnosis = analyzer.hallucination_root_cause()
        assert diagnosis is not None
        assert diagnosis.hallucination_rate > 0

    def test_grounded_answer_no_hallucination(self, rag_trace):
        analyzer  = TraceAnalyzer(rag_trace)
        diagnosis = analyzer.hallucination_root_cause()
        assert diagnosis is not None
        assert diagnosis.hallucination_rate == 0.0

    def test_hallucination_diagnosis_has_cause(self, hallucination_trace):
        analyzer  = TraceAnalyzer(hallucination_trace)
        diagnosis = analyzer.hallucination_root_cause()
        assert diagnosis.likely_cause

    def test_hallucination_lists_unsupported(self, hallucination_trace):
        analyzer  = TraceAnalyzer(hallucination_trace)
        diagnosis = analyzer.hallucination_root_cause()
        assert len(diagnosis.unsupported_sentences) > 0


# ── Cost (10 tests) ───────────────────────────────────────────

class TestCostTracker:

    def test_cost_for_tokens(self, cost_tracker):
        cb = cost_tracker.cost_for_tokens("gpt-4o", 1000, 500)
        assert cb.total_cost > 0

    def test_input_output_cost_separate(self, cost_tracker):
        cb = cost_tracker.cost_for_tokens("gpt-4o", 1_000_000, 1_000_000)
        assert cb.input_cost  == 2.50
        assert cb.output_cost == 10.00

    def test_mock_model_is_free(self, cost_tracker):
        cb = cost_tracker.cost_for_tokens("mock-model", 1000, 1000)
        assert cb.total_cost == 0.0

    def test_unknown_model_zero_cost(self, cost_tracker):
        cb = cost_tracker.cost_for_tokens("unknown-model-xyz", 1000, 1000)
        assert cb.total_cost == 0.0

    def test_cost_for_trace(self, cost_tracker, rag_trace):
        cb = cost_tracker.cost_for_trace(rag_trace, model="gpt-4o-mini")
        assert cb.prompt_tokens == 150
        assert cb.completion_tokens == 40

    def test_gpt4o_more_expensive_than_mini(self, cost_tracker):
        big   = cost_tracker.cost_for_tokens("gpt-4o", 1000, 1000)
        small = cost_tracker.cost_for_tokens("gpt-4o-mini", 1000, 1000)
        assert big.total_cost > small.total_cost

    def test_cost_for_many_traces(self, cost_tracker, rag_trace):
        summary = cost_tracker.cost_for_many([rag_trace, rag_trace, rag_trace])
        assert summary["trace_count"] == 3
        assert "projected_1m_traces" in summary

    def test_compare_models_sorted(self, cost_tracker):
        results = cost_tracker.compare_models(1000, 1000)
        costs   = [r.total_cost for r in results]
        assert costs == sorted(costs)

    def test_compare_models_excludes_mock(self, cost_tracker):
        results = cost_tracker.compare_models(1000, 1000)
        models  = [r.model for r in results]
        assert "mock-model" not in models

    def test_projection_scales_linearly(self, cost_tracker, rag_trace):
        summary = cost_tracker.cost_for_many([rag_trace], model="gpt-4o")
        # 1M projection should be 1000x the 1k projection
        ratio = summary["projected_1m_traces"] / summary["projected_1k_traces"]
        assert abs(ratio - 1000) < 1
