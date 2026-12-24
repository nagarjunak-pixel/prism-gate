# PrismGate

[![PrismGate CI](https://github.com/nagarjunak-pixel/prism-gate/actions/workflows/ci.yml/badge.svg)](https://github.com/nagarjunak-pixel/prism-gate/actions/workflows/ci.yml)
[![Release v1.6.0](https://img.shields.io/badge/release-v1.6.0-1f6feb.svg)](https://github.com/nagarjunak-pixel/prism-gate/releases/tag/v1.6.0)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TypeScript 5.6](https://img.shields.io/badge/TypeScript-5.6-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Coverage 98.1%](https://img.shields.io/badge/coverage-98.1%25-10B981)](#verification--quality-gates)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-10b981.svg)](LICENSE)

**PrismGate** is an OpenAI-compatible, multi-tenant **LLM gateway prototype** written in Python. It combines an adaptive concurrency limiter based on TCP Vegas / Netflix Gradient2 ideas, per-tenant token-bucket admission with priority shedding, a heuristic complexity-based cascade router with a feature-hashing response cache, a rule-based claim-faithfulness checker, and **Population Stability Index (`PSI`)** / **Base-2 Jensen-Shannon Divergence (`JSD`)** drift detectors.

It is a reference implementation for exploring these control-plane techniques, not a production gateway. The bundled benchmark runs against a simulated upstream pool (synthetic latencies and a static price table for `gemini-2.5-flash`, `vllm-qwen-32b`, `gemini-2.5-pro`, `claude-sonnet-4`); in that simulation, cascade routing plus caching reduced modeled spend by **57.16%** versus pinning every request to `claude-sonnet-4`. An HTTP adapter can proxy a real OpenAI-compatible endpoint, but it has not been benchmarked here.

---

## Live PrismGate Multi-Tenant Control Plane (TCP-Vegas, FinOps Cascade & Drift Lab)

![PrismGate Control Plane — TCP-Vegas Adaptive Concurrency, Speculative FinOps Cascade & PSI/JSD Statistical Drift](docs/assets/workbench-preview.png)

---

## Core Architecture

```mermaid
flowchart LR
    SDK["OpenAI Client / SSE"] --> Gate["PrismGate FastAPI (/v1/chat/completions)"]
    Gate --> Adm["Dual Token-Bucket + ≥85% Priority Shedder"]
    Adm --> Cache["Tenant-Isolated Signed-Hash Cache"]
    Cache -- "Miss" --> Cascade["Complexity Classifier [0..1]"]
    Cascade -- "Simple (<0.48)" --> Fast["Fast Vegas Pool (Flash / Qwen-32B)"]
    Cascade -- "Complex (>=0.48)" --> Front["Higher-Tier Vegas Pool (Pro / Sonnet-4)"]
    Fast -- "Low Confidence / Faithfulness" --> Front
    Fast --> Eval["Atomic Claim-Faithfulness Judge"]
    Front --> Eval
    Eval --> Drift["PSI + Jensen-Shannon Drift Plane"]
```

### Five Control-Plane Subsystems

1. **TCP-Vegas / Netflix Gradient2 Adaptive Concurrency (`src/prism_gate/concur/vegas_limiter.py`)**:
   - Continuously estimates upstream standing queue depth $\hat{Q} = \text{inflight} \times (1 - \text{RTT}_{\min} / \text{RTT}_{\text{sample}})$.
   - Expands `max_inflight` additively when $\text{RTT}_{\text{sample}}$ tracks $\text{RTT}_{\min}$, holds steady inside the Little's Law equilibrium band, and backs off multiplicatively on standing queue buildup or HTTP `429`/`503` throttling—with non-blocking sibling failover across same-tier providers.
2. **Hierarchical Multi-Tenant Admission & Priority Load Shedding (`src/prism_gate/admission/token_bucket.py`)**:
   - Atomic per-tenant dual token buckets (**Requests-Per-Second** + **Tokens-Per-Minute**) with post-completion token reconciliation.
   - Progressive gateway load shedding above **85% utilization**: sheds `BATCH_BACKGROUND` at $\ge 85\%$ and `INTERACTIVE` at $\ge 95\%$, preserving emergency capacity for `CRITICAL` tier SLOs without burning shed tenants' own RPS/TPM budgets.
3. **Speculative Complexity Cascade Router & Signed-Hash Semantic Cache (`src/prism_gate/routing/cascade_router.py`)**:
   - Sub-50µs structural complexity scorer evaluating reasoning depth, code/math density, constraint density, and multi-hop markers.
   - **Tenant-Isolated Signed Feature-Hashing Cache** ($D = 256$ Weinberger random projections + numeric & negation parity guards) ensuring zero cross-tenant or cross-RAG-context leakage.
   - Honest FinOps ledger tracking exact actual spend (including dual fast+higher-tier charges on cascade escalations) against counterfactual static single-model pinning.
4. **Online Claim-Level Groundedness / Hallucination Judge (`src/prism_gate/evals/faithfulness.py`)**:
   - Decomposes completions into atomic claims and verifies canonicalized currency/dosage/percentage literals (`$12.4M` vs `$18.9M`, `5mg` vs `500mg`), domain entities, and clinical/financial antonym polarity against retrieved RAG context chunks.
   - Prevents hallucinated completions from poisoning the semantic cache.
5. **Statistical Distribution-Shift Plane (`src/prism_gate/drift/detectors.py`)**:
   - **Population Stability Index (`PSI`)** across decile-binned prompt length, complexity, and latency distributions.
   - **Base-2 Jensen-Shannon Divergence (`JSD` $\in [0, 1]$ bits)** over token and topic distributions, property-tested via `Hypothesis` for exact identity ($\text{JSD}(P,P)=0$), bit-for-bit symmetry ($\text{JSD}(P,Q)=\text{JSD}(Q,P)$), and unit-interval boundedness.

---

## Measured Benchmark Performance

Executed locally on Apple Silicon (Python 3.12.12, `uv run prism benchmark --requests 300 --concurrency 32` with mid-run upstream congestion injection):

| Metric | Measured Value | Notes |
| :--- | ---: | :--- |
| **Gateway Control-Plane Overhead (`p50 / p95 / p99`)** | **`0.067 / 0.126 / 0.137 ms`** | Admission + Complexity + Signed-Hash Cache + Vegas Lease |
| **End-to-End Inference Latency (`p50 / p95 / p99`)** | **`15.90 / 62.15 / 72.02 ms`** | Mixed Fast, Cache Hit, Escalated, and Pro/Sonnet-4 traffic |
| **Sustained Gateway Throughput** | **`4,666.6 req/s`** | `300` requests @ `32` concurrent async workers |
| **FinOps Net Inference Cost Reduction** | **`57.16%`** | `$0.040807` actual vs `$0.095247` static `claude-sonnet-4` pin |
| **Tenant-Isolated Semantic Cache Hit Rate** | **`17.5%`** | Zero cross-tenant leakage; numeric/negation guarded |
| **`CRITICAL` Priority Tier Preservation** | **`97.5%` (`117 / 120`)** | Protected by progressive `BATCH_BACKGROUND` shedding at $\ge 85\%$ util |

---

## Scope & Limitations

- **Scale:** ~4.5k lines of Python in `src/prism_gate` (plus ~1.3k lines of tests) and a ~1.4k-line React/TypeScript demo UI. Single-process, in-memory state (token buckets, limiters, cache); no persistence, distributed coordination, or hardened auth.
- **Benchmarks are simulated:** the numbers above come from `prism benchmark` against `SimulatedUpstreamPool` (synthesized completions, simulated RTTs with injected congestion, static per-model prices) on 300 requests built from a small set of hand-written prompts, run on one Apple Silicon laptop (CPU only). Throughput and latency reflect gateway overhead plus scaled simulated sleeps, not real model serving; the cost reduction is a modeled figure.
- **Heuristic components:** the complexity scorer uses lexical/structural features; the "semantic" cache uses signed feature hashing of words and bigrams (lexical similarity, no embedding model); the faithfulness judge is a regex/lexical rule checker (numbers, units, entities, antonyms), not an NLI or LLM judge.
- **Verification:** JSD/PSI properties (identity, symmetry, boundedness) are checked with `Hypothesis` property-based tests, which is testing rather than formal proof.
- **Not production-hardened:** the gateway has not been load-tested against real providers or deployed in production; treat it as an educational reference.

---

## Quickstart

### 1. Install & Run Interactive Control-Plane Showcase

```bash
uv sync --python 3.12 --all-extras

# Run interactive routing, Vegas adaptation, RAG hallucination judge & drift demo
uv run prism demo

# Verify PSI & Jensen-Shannon mathematical invariants across traffic regimes
uv run prism drift-check

# Run 300-request concurrent load & FinOps benchmark
uv run prism benchmark --requests 300 --concurrency 32
```

### 2. Build the Dark-Mode Observability UI & Launch the Gateway

```bash
cd ui && npm install && npm run build && cd ..
uv run prism serve --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` to explore the 4-tab **PrismGate Control Plane Console**:
- **Live OpenAI Chat / SSE Playground** (`text/event-stream` token streaming + live `prism_meta` FinOps & complexity breakdown)
- **Vegas Concurrency & Cascade FinOps Telemetry** (dynamic `inflight / max_inflight` ceilings, RTT gradients, and one-click 200-request load burst)
- **Claim-Faithfulness Hallucination Inspector** (atomic claim verification for clinical & financial RAG)
- **PSI & Jensen-Shannon Drift Lab** (interactive decile histograms & `NO_DRIFT` / `MODERATE_DRIFT` / `CRITICAL_DRIFT` simulator)

### 3. Drop-In OpenAI REST & SSE Streaming Usage

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "prism-auto",
    "stream": true,
    "tenant_id": "tenant-enterprise-01",
    "priority": "CRITICAL",
    "messages": [
      {"role": "user", "content": "Summarize Q3 revenue and GAAP operating margin."}
    ],
    "rag_context": [
      "Acme Corp reported Q3 2025 revenue of $12.4M with GAAP operating margin of 18.5%."
    ]
  }'
```

Prometheus scrape endpoint is exposed natively at `GET /metrics` (`text/plain; version=0.0.4`). To proxy live external OpenAI-compatible upstreams (`vLLM`, `SGLang`, OpenAI, Gemini), set `PRISM_UPSTREAM_BASE_URL` and `PRISM_UPSTREAM_API_KEY`.

---

## Documentation & Architecture Decision Records

- [System Architecture & Request Lifecycle](docs/architecture.md)
- [Mathematical Foundations (Vegas, Signed Hashing, PSI & Base-2 JSD)](docs/mathematical-foundations.md)
- [ADR 0001 — TCP-Vegas & Netflix Gradient2 Concurrency Control](docs/adr/0001-tcp-vegas-gradient-concurrency-control.md)
- [ADR 0002 — Speculative Complexity Cascade Routing & Semantic Cache](docs/adr/0002-speculative-complexity-cascade-routing.md)
- [ADR 0003 — Dual PSI & Base-2 Jensen-Shannon Drift Detection](docs/adr/0003-jensen-shannon-and-psi-drift-detection.md)
- [ADR 0004 — Online Atomic Claim-Faithfulness Verification](docs/adr/0004-atomic-claim-faithfulness-verification.md)

---

## Verification & Quality Gates

```bash
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy src
uv run pytest --cov=prism_gate --cov-fail-under=95 --cov-report=term-missing
cd ui && npm ci && npm run build
```

---

## v1.6.0 — Compact Local Worker Tier, Cross-Provider Failover & Span-Attributed FinOps (`src/prism_gate/routing/local_worker_failover_router.py`)

- **Compact Local & Unified-Memory Failover Router (`LocalWorkerFailoverRouter`, `POST /api/v1/routing/local-failover-route`):** Filters inference endpoints deterministically across health, context window, local VRAM/unified-memory budgets, zero-retention policy, quality floor, and latency SLO, building a diverse cross-provider failover chain so a single vendor outage cannot stall workflows.
- **OpenTelemetry-Compatible `cost_per_verified_task` Ledger (`TaskAttributionSpan.to_otel_dict()`):** Emits zero-dependency W3C trace/span IDs and flat GenAI semantic-convention attributes measuring honest verified task cost (raw token spend, retries, failover attempts, amortized local hardware cost, and human escalation spend) alongside rolling fleet `local_share_pct` and `frontier_pin_savings_pct`.

## v1.5.0 — Agent Model-Handoff Switch Router & Parallel Fan-Out Budget Controller (`src/prism_gate/routing/handoff_switch_router.py`)

- **Deterministic Small-to-Frontier Model Handoff (`ModelHandoffSwitchRouter`, `POST /api/v1/routing/handoff-switch`):** Evaluates per-turn small-model confidence, structured schema failures, tool-error cascades, domain risk tier, anti-oscillation cooldowns, and hard workflow USD budget caps before escalating an agent step to a frontier checkpoint.
- **Parallel Small-Agent Fan-Out vs Single-Frontier Comparator (`compare_fanout_vs_frontier`):** Compares `K` parallel low-effort sub-agents plus synthesis against a single frontier reasoning call under an explicit domain accuracy floor, preventing benchmark-blind cost optimizations on high-precision domains.

## v1.4.0 — AI CoE Multi-Tenant Capacity & Tool-Latency Bottleneck Profiler (`src/prism_gate/routing/coe_profiler.py`)

- **Inference-to-Tool Bottleneck Profiler (`CoECapacityAndToolLatencyProfiler`, `POST /api/v1/routing/coe-profile`, `arXiv:2612.06141`):** Decomposes agentic turn latency into `inference_ms` vs `mcp_tool_ms`, flagging when `10x` faster serving pushes unbatched MCP/API calls past `65%` of total turn time, and models `1..64` concurrent multi-tenant CoE throughput scaling across shared GPU pools.

## v1.3.0 — CADENCE SLA-Slack Speculative Controller & Verified Workflow Unit Economics (`src/prism_gate/routing/cadence_speculation_controller.py`)

- **SLA-Slack Speculative Decoding Controller (`CadenceSpeculationController`, `POST /api/v1/routing/cadence-step`, `arXiv:2612.04294`):** Bounds per-step draft-token verification depth `draft_k` by the tightest co-batched tenant Inter-Token Latency (`ITL`) slack and marginal acceptance efficiency $\alpha^k$, preventing static speculative decoding from inflicting tail-latency SLA regressions on co-scheduled interactive tenants.
- **Verified Workflow Unit Economics (`compute_workflow_unit_economics`):** Computes verified `$ / completed workflow` net of retry spend, semantic cache savings, and human review escalations alongside the multiple by which raw token-only accounting understates unit cost.

## v1.2.0 — Zero-Retention Policy Router & Sub-6 GB Ternary Local Failover (`src/prism_gate/routing/zero_retention_policy.py`)

- **Zero-Retention Policy Router (`ZeroRetentionPolicyRouter`, `POST /api/v1/routing/zero-retention`):** Inspects prompts and serialized tool arguments for regulated PII (email, card/national ID, IBAN), proprietary git diffs / private keys, and sovereign tenant flags, deterministically blocking `telemetry_retained` and `ephemeral_30d` cloud endpoints whenever `data_retention="zero"` is required.
- **Compact Ternary Local Failover (`bonsai-27b-ternary-5.9gb`):** Supports air-gapped and sovereign tenancy failover to `<6 GB` 1.58-bit/ternary local tool-calling endpoints while enforcing explicit VRAM budget ceilings.

## v1.1.0 — Bounded Zero-Text Decision Router, PipeAxes Prefill Slicer & Switch-Adapted Drift (`src/prism_gate/routing/bounded_decision_router.py`)

- **Bounded Zero-Text Decision Router (`BoundedDecisionRouter`, `POST /api/v1/routing/bounded-decision`):** Routes closed-set `1-of-N` classification and ranking decisions via calibrated softmax margins and normalized Shannon entropy (`0` prose generation), while flagging `bfloat16` near-tie logit margins (`arXiv:2611.34462`) for `float32` tie-break or looped-depth escalation (`arXiv:2611.34923`).
- **Latency-Slack Prefill Slicer (`compute_pipeaxes_slice_plan`, `arXiv:2611.34615`) & Signed Receipts (`SignedBillingReceipt`, `arXiv:2611.34623`):** Sizes `64K`-context prefill micro-slices with Hadamard-`INT4` activation transport so interactive `<2s` TTFT SLO traffic is not head-of-line blocked, paired with `SwitchAdaptedDriftTracker` (`arXiv:2611.34905`) and `HMAC-SHA256` stream-verified billing receipts.

## Enterprise AI Reference Suite Integration

PrismGate serves as **Pillar 3 (High-Throughput Inference Control Plane, Faithfulness & Statistical Drift)** in a cohesive 3-system enterprise AI architecture:
1. **[`aegis-runtime`](https://github.com/nagarjunak-pixel/aegis-runtime)** — Zero-Trust Agentic Control Plane, `.aegis` AST Policy Compiler, & Cryptographic ERP Saga Engine.
2. **[`company-os`](https://github.com/nagarjunak-pixel/company-os)** — Multi-Agent Enterprise Operating System, Durable Workflow Execution, & Governance Control Plane.
3. **[`prism-gate`](https://github.com/nagarjunak-pixel/prism-gate)** — OpenAI-Compatible Streaming Gateway, TCP-Vegas Concurrency Controller, Speculative Cascade Router, & `PSI`/`JSD` Drift Plane.

---

## Author & License

Created and maintained by **Nagarjuna Kamireddy** (`writetonagarjuna@gmail.com`).  
Licensed under the [Apache License, Version 2.0](LICENSE).

---

## Portfolio & Links
Built by **[Nagarjuna Reddy Kamireddy](https://nagarjunak-pixel.github.io/)** (*Nagarjuna Kamireddy / Nagarjuna K*) — Lead AI Architect, GenAI & Agentic AI Lead, and Corporate AI Trainer (22 years across Enterprise Data, SAP HANA & Production AI; AWS Certified Solutions Architect – Professional & NVIDIA-Certified Professional: Agentic AI).

- **Portfolio:** [https://nagarjunak-pixel.github.io/](https://nagarjunak-pixel.github.io/)
- **Case Studies & Technical Articles:** [Case Studies](https://nagarjunak-pixel.github.io/case-studies.html) · [Architecture Articles](https://nagarjunak-pixel.github.io/articles.html) · [10-Mandate Role Fit](https://nagarjunak-pixel.github.io/roles.html)
- **Curriculum Vitae & LinkedIn:** [Resume](https://nagarjunak-pixel.github.io/resume.html) · [LinkedIn](https://www.linkedin.com/in/nagarjuna-kamireddy)
