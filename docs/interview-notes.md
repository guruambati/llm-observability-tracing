# Interview Notes — LLM Observability & Tracing

## What I Built

A LangSmith/Langfuse-style tracing framework. Captures LLM pipeline execution
as a tree of spans, then analyses traces for latency bottlenecks, token cost,
and hallucination root cause.

## How I'd Explain It in an Interview

> "When an LLM app gives a bad answer in production, the question is always 'why?'
> Was it the retrieval — did we pull the wrong chunks? Was it the generation — did
> the model ignore good context? Was it latency — did something time out?
>
> You can't answer those questions without tracing. I built a tracer that wraps
> each pipeline step in a span, recording timing, tokens, inputs, and outputs.
> The spans form a tree, exactly like LangSmith or Langfuse.
>
> The analyzer is where the real value is. The latency breakdown tells me retrieval
> took 80% of the time, so that's where to optimise. The hallucination root cause
> analyzer takes the final answer, splits it into sentences, and checks each one
> against the retrieved chunks — so I can point at the exact sentence that wasn't
> grounded and say 'the model invented this; the retrieved chunks never mentioned it.'
>
> The cost tracker matters at scale. A single inefficient prompt template that adds
> 500 tokens per call costs real money at a million calls a day. The tracker projects
> monthly cost and compares models, so you can see GPT-4o-mini does the job at 6%
> of the GPT-4o cost."

## Why This Is Senior/Staff Level

Most engineers can call an LLM API. Few instrument the pipeline so that when it
fails, they can trace the failure to its root cause. Observability is an operational
skill — it's what you need to run an LLM system in production, not just build a demo.

## What I'd Add Next

1. OpenTelemetry export so traces flow into Datadog / Grafana
2. Real Langfuse SDK integration alongside the custom tracer
3. Automatic alerting when hallucination rate or P99 latency crosses a threshold
4. Trace sampling for high-volume production (capture 1% of traces in detail)
