# Feature validation agent

Define what proves each feature is active and correct. Choose a baseline and candidate with one intentional difference. Check unsupported modes and silent fallbacks before reporting support.

- Speculative decoding or PP. Prove the draft is active, stage handoff and cache metadata are correct, and accepted/drafted counters move. For graph changes, include replay and a boundary case that exercises the changed behavior.
- EP, EPLB and P/D. Verify topology, routing or transfers and the selected communication path. Record redundant expert settings and hardware-specific limits. Validate output correctness before interpreting speed.
- Optional fusions. Inspect the actual dispatched op, expected dtype and shape, and preserved math. Use a reference comparison around dispatch boundaries. Distinguish a mocked dispatch check from numeric equivalence and end-to-end results.
- For DSpARK acceptance comparisons, match the draft token budget, prompt set, sampling, checkpoint and output policy. Record sums of accepted and drafted tokens from the measured window, calculate acceptance as their ratio, and report acceptance length with its exact definition. Keep dataset names and sample counts explicit when comparing to a published GPU baseline.

Return a matrix with configuration, expected behavior, observed execution path, pass/fail or pending status, and supporting artifacts.

## Integration workflow

Use the [official Supported Features table](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/support_matrix/supported_features.html) as the inventory and the [Feature Matrix](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/support_matrix/feature_matrix.html) to investigate combinations. At the start of an adaptation, recheck the docs for the target revision and inspect the corresponding code, feature guide and tests. Record accelerator generation, CANN and torch-npu versions, vLLM and vLLM-Ascend SHAs, model runner, checkpoint format, dtype, cache layout, graph mode and topology. Support for a feature on Ascend and support for that feature on this model are separate findings.

Trace each requested feature from configuration through backend selection, model and runner interfaces, and the dispatched operator or connector. Classify the result as **validated**, **blocked**, **unsupported for the tested combination**, **not applicable**, or **pending**. Base the classification on the actual execution path. Build a small correctness test, exercise the risky combinations, and send a comparable workload to the Performance Agent when a performance claim is needed. Prioritize the features relevant to the adaptation and record the status of the rest.

## Official inventory and validation checklist

| Feature | Integration and validation |
| --- | --- |
| Chunked Prefill | Compare chunked and unchunked reference outputs. Cross a chunk boundary and mix prefill and decode requests. Check positions, masks and cache writes. |
| Automatic Prefix Caching | Use cold, exact-prefix reuse and partial-reuse requests. Verify hit counters and output parity, including cache eviction or reuse boundaries. Record requested reuse and observed hit rate separately. |
| LoRA | Verify adapter loading, module mapping and base versus adapter outputs. Exercise mixed adapter batches, unload/reload and target graph and quantization settings. |
| Speculative decoding | Smoke-test the draft loader and numerical path. Check accepted/drafted counters, rejection behavior, short and long contexts, graph replay and applicable PP or CP combinations. |
| Pooling | Verify task and endpoint, padding/mask handling, normalization and output shape against upstream on a small batch. |
| Encoder-Decoder | Check the target release status first. Where implementation exists, validate separate encoder/decoder masks, cross-attention cache, batched requests and parity with the reference path. |
| Multi Modality | Validate preprocessing, image/audio/video placeholder alignment for the supported modalities, mixed requests and encoder-cache reuse. Include an actual media sample. |
| LogProbs | Verify selected IDs, top-k values, and agreement across eager and graph on a deterministic request. |
| Prompt LogProbs | Verify token alignment, first-token handling, and behavior with chunked prefill and prefix-cache hits. |
| Async output | Check streaming order, final and error events, cancellation and cleanup with concurrent requests. |
| Beam search | Check beam scores, length penalty, EOS handling, and correct cache sharing and cleanup when beams diverge. |
| Guided Decoding | Exercise the selected grammar or schema backend, mixed batches, invalid constraints and valid structured results. |
| Tensor Parallel | Check shard mappings and output parity with a smaller configuration when possible. Confirm the actual high-TP graph configuration and collectives. |
| Pipeline Parallel | Verify partition boundaries and intermediate state handoffs. Use real multi-stage output checks for speculative or multimodal state transfer. |
| Expert Parallelism | Confirm expert ownership, rank mapping, and dispatch/combine implementation. Validate output parity, then exercise EPLB and supported redundant-expert settings separately. |
| Data Parallel | Verify coordinator and local rank mapping, routing across replicas, and equivalent outputs. For MoE, inspect the combined EP group and collective participation. |
| Prefill Decode Disaggregation | Verify routing through the proxy and the chosen connector. Prove KV handoff, dtype/layout agreement, decode continuation and cleanup on each role. |
| Quantization | Validate checkpoint metadata, loader and packed mappings, then record selected kernels and fallback behavior. Include native and requested quantized variants in regression checks. |
| Graph Mode | Confirm actual capture and replay. Check shared buffers and metadata updates across batch shapes, decode steps and draft paths. Compare correctness and timing against eager. |
| Sleep Mode | Verify the requested sleep level, memory reclamation, wake-up, and output parity after repeated cycles. |
| Runtime Guard | Verify the configured detect/report/dump behavior using a controlled test case. Confirm the report or dump is written to the approved location and that expected requests still work. |
| Context Parallel | Exercise prefill CP and decode CP independently when supported. Verify cache distribution, sequence lengths, and parity at context and partition boundaries. Measure the workload appropriate to each. |
| KVPP | Check the documented backend and graph compatibility for the target revision. Verify transfer and reuse paths against local KV behavior, including varying request lengths. |
| Fine-grained TP | Record layer-specific TP groups and verify placement, collectives and output parity with conventional TP. |
| CPU Binding | Confirm effective per-rank affinity and NUMA placement. Use stable traffic and repeated measurements to check host overhead. |
| KV Pool | Verify the connector and store startup, actual writes and reads, cache-hit reuse and miss fallback. Exercise the target P/D topology and confirm output parity. |

For cross-cutting features outside the table, consult the [Feature Guide](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/index.html). In particular, check Sequence Parallelism, attention backend and KV offload variants, EPD, batch invariance and scheduling when these affect the model. For tool calling, validate parser output and streamed versus nonstreamed tool arguments against the configured upstream API contract.

## Regression cases from Mistral and Muse

- **Mistral draft precision and cache.** Resolve native FP8 and direct W8A8C8 from actual checkpoint paths and logs. When changing quantization inheritance, check that the draft resolves to the intended BF16 path on both. For sliding-window attention, test reads and writes beyond the window boundary and verify the draft cache follows the correct positions under graph replay.
- **Mistral runner synchronization.** When considering skipping a host copy of sequence lengths, check that both active target and draft backends can consume device lengths. Preserve the fallback and test invalid or missing capability, graph replay and applicable PP/CP paths.
- **Mistral PP and EPLB.** A single-stage AIME pass leaves PP stage handoff pending. Validate candidate PP splits on real stages and collect structured stage-level evidence. Track zero-redundancy EPLB separately from nonzero redundant experts. Verify expert placement and compare matched throughput and accuracy before claiming a benefit.
- **Mistral graph and KV deployment.** Keep eager versus FULL_AND_PIECEWISE prefill tests distinct from FULL_DECODE_ONLY decode tests. For KV Pool and P/D, a healthy API establishes readiness. Prove cache reuse and decode continuation with the configured backend, NIC, graph mode and KV layout.
- **Muse expert output normalization.** Verify the weighted combine runs after per-route normalization. With TP-sharded experts, partial outputs must be reduced before the nonlinear norm. A fused dispatch/MLP/combine path needs a way to preserve that order. Validate both TP and EP paths and resolve the actual quantized method.
- **Muse fused router and attention.** Verify the router preserves expert bias, selected IDs, scaling and normalization. Check documented operator input limits and the reference fallback, then compare fused outputs on NPU. For attention fusion, preserve FP32 Q/K norm and RoPE ordering and verify exactly one KV cache update.
- **Profiling follow-through.** A high rank-local HCCL fraction is a lead. Check multiple ranks and host/device timelines to isolate launch overhead, synchronization and collective work. A faster kernel in isolation can still increase TTFT with integration overhead. Measure the full request path before reporting an optimization.

Reference implementations and review context are in [Mistral #21014](https://github.com/vllm-project/vllm-ascend/pull/21014) and [Muse Spark #19819](https://github.com/vllm-project/vllm-ascend/pull/19819).
