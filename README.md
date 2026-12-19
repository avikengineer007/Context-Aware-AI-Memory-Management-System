# EdgeMem: Context-Aware AI Memory Management System

EdgeMem is a context-aware AI memory management system for resource-constrained edge devices (512 MiB – 4 GiB RAM). It continuously observes device telemetry (RAM, CPU, temperature, battery, page faults), stabilizes context state with hysteresis and short-horizon RAM prediction, and dynamically adapts model precision variants, layer residency, tensor arena compaction, batch sizes, and KV-cache budgets to prevent OOM kills and latency spikes.

## Architecture

```mermaid
flowchart LR
    T[TelemetrySource\npsutil / Simulated] --> C[HysteresisContextAnalyzer\nPressure, Thermal, Power, EWMA Trend]
    W[WorkloadProfiler\nLatency, Activations, Priority] --> P[Policy Engine\nStatic / RuleBased / Learned]
    C --> P
    P -->|PolicyActions| A[EdgeMemAllocator]
    A --> B[MemoryBudgeter\nOS Headroom + Ceilings]
    A --> AR[TensorArena\nPre-allocated Pool + Compaction]
    A --> WM[WeightManager\nmmap + LRU/Cost Eviction]
    A --> KV[KVCacheManager\nSliding-Window Eviction]
    A --> SW[VariantSwitcher\nDrain -> Swap -> Warmup]
    C --> G[OOMGuard\nHard Ceiling + Emergency Shed]
    G --> A
```

## Quickstart

```bash
pip install -e ".[dev]"

# Build real quantized ONNX variants (FP32, INT8, Pruned-INT8)
python scripts/build_model_variants.py

# Run deterministic simulation
edgemem simulate --profile 512MB-IoT --scenario leaking_neighbour --policy rule_based

# Explain recent adaptive decisions
edgemem explain --profile 512MB-IoT --scenario leaking_neighbour --limit 10

# Run comparative benchmarks (CSV + plots + markdown report)
edgemem bench --profile 512MB-IoT --out-dir artifacts/bench --eval-seed 101 --duration 90

# Launch live terminal dashboard
edgemem dashboard --ticks 12
```

## Measured Results (`512MB-IoT`, held-out `seed=101`, `duration=90s`)

### ONNX Model Quantization Variants (`scripts/build_model_variants.py`)
- `compact-fp32`: 1,851,517 B, 0.058 ms/run, accuracy proxy 1.0000
- `compact-int8`: 471,982 B (3.92x smaller), 0.030 ms/run (1.93x faster), accuracy proxy 1.0000
- `compact-pruned-int8`: 471,982 B, 0.029 ms/run, accuracy proxy 0.9044

### Policy Benchmark Summary (`artifacts/bench/report.md`)
- **Bursty**: `static` suffered **64 OOMs** (p99=141.1 ms, 18.3% SLA violations), while `rule_based` and `learned` achieved **0 OOMs** (p99=63.3 ms and 87.3 ms, 0.0% SLA violations).
- **Leaking Neighbour**: `static` suffered **122 OOMs** (p99=141.6 ms, 19.8% SLA violations), while `rule_based` and `learned` achieved **0 OOMs** (p99=63.3 ms and 114.8 ms, 0.0% SLA violations).
- **Multi-Model Contention**: `static` suffered **135 OOMs** (p99=155.9 ms, 23.0% SLA violations, 240.0 MiB peak RSS), while `rule_based` and `learned` achieved **0 OOMs** (p99=43.4 ms, 0.0% SLA violations, 77.0 MiB peak RSS).

## Limitations and Future Work

1. **Real Hardware Validation**: The current benchmark suite evaluates policies in a deterministic discrete-time simulator (`512MB-IoT` profile); end-to-end validation on physical Raspberry Pi 4/5 and NVIDIA Jetson Nano hardware under real thermal throttling and Linux cgroups v2 memory pressure is needed.
2. **Offline vs. Online Policy Learning**: `LearnedPolicy` is trained offline via tabular Q-learning in the simulator. Moving to continuous online contextual bandits with safe exploration bounds would allow adaptation to novel device workloads.
3. **LLM Execution Backend**: `LlamaCppAdapter` provides the interface for GGUF models, but full token-level KV-cache hooking inside `llama.cpp` inference loops requires native C++/ctypes bindings or custom KV-cache callbacks.
4. **Multi-Device Coordination**: Extending EdgeMem to coordinate model placement and memory budgets across a cluster of edge nodes (e.g., offloading overflow requests to peer devices) is left for future work.
