# Performance agent

Define the baseline and the single change under test. Keep hardware, checkpoint, topology, graph mode, cache state, workload lengths and concurrency fixed unless one is the experiment variable. Warm up separately and record actual input/output token counts.

## AISBench workload

- Use AISBench as the default end-to-end benchmark. Start from the team's saved config and record the AISBench version, exported config and raw results directory. Confirm that the client is hitting the expected endpoint and that the server counters show the intended load.
- Resolve input/output token targets, max generation length, prompt distribution, sampling parameters, stop behavior, concurrency and request rate before sending load. Ask the requester for missing acceptance criteria. For an external baseline, use its primary report or published harness and record any gaps. Keep the request-rate policy explicit even when using a fixed-concurrency closed-loop run.
- For a simple decode sweep, concurrency 1/4/8 is a useful starting point. For TTFT isolation, a historical workload used 16K and 64K inputs with one output token. For long-context end-to-end comparisons, use the actual target workload (for example 16K/1K or 128K/1K) and verify token counts at the server. Keep GSM8K or other acceptance-team workloads aligned on the same data and prompt construction when requested.
- For prefix-cache A/B, record the configured cache mode, prefix reuse in the workload and observed cache-hit metrics. Control warmup and cache state between runs. Treat a 90% shared prefix or a 90% workload target separately from a measured 90% hit rate.

## Profiling and proof

- For prefill, use short output and report TTFT. For decode, choose an output long enough to measure steady state and report TPOT and throughput. Record sample count and median or percentiles at each concurrency.
- Use device traces plus host timelines to distinguish operator cost, launch or dispatch gaps, collective wait, and extra kernels. Rank-local kernel percentages can motivate investigation. Verify the end-to-end effect independently.
- Prove the optimized path executed. Compare before/after latency and throughput on the same workload, then run a correctness check appropriate to the change.
- Run clean timing with profiling disabled. Capture a separate bounded trace with matching workload and warmed graph shapes. For distributed jobs, capture enough ranks to distinguish a collective's execution from time spent waiting for another rank.
- Record p50/p95 TTFT and TPOT where available, output and request throughput, request errors and completed samples. Keep client-observed ITL separate from TPOT. With speculative decoding, multiple accepted tokens can arrive in a single chunk. Inspect stream accounting and accepted/drafted counters before interpreting a matching ITL and TPOT.

## Document Triton operator evidence

- Put correctness, graph replay and timing results in each operator's own doc. Record hardware and runtime versions, input shapes and dtypes, sampling of timings and the reproduction command. Move relevant evidence and update links before removing a combined report.
- Report synchronized wrapper wall time separately from graph replay or device kernel time. Label prior measurements with the tested revision. Use a matched serving benchmark for claims about model-level TTFT, TPOT or throughput.
- In a serving A/B, record which kernels each arm actually selected. If one fusion fell back, limit the claimed effect to the active paths. Keep timing units, the measured scope (single kernel or complete preparation), paired sample counts and numeric validation with the corresponding table.
- When a follow-up raises a dispatch limit, update the operator doc with the new boundary, the first fallback size, changed-input replay coverage and the verified case count. Retain earlier tables with their original protocol when the new benchmark measures a different path. Link the detailed report from a short validation note in the parent PR.

Return the workload manifest, traces, before/after table, correctness evidence and remaining uncertainty.

## Qualify dispatch thresholds

- When a dispatch refactor moves the fallback or narrows a guard, verify which path ran before comparing performance. Include the expected fused workload and a valid input that should fall back. Measure host wrapper or dispatch cost separately from device kernel and graph-replay time.
- Measure the full wrapper and relevant operator sequence at typical sizes, the dispatch boundary and the first fallback size. Include graph replay when it is the production path. Record the fallback decision and correctness alongside timing.
- Claim operator-level improvement from operator measurements and serving improvement from matched serving measurements. Check whether surrounding casts, copies or metadata preparation offset a faster kernel.
