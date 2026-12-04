# Performance agent

Define the baseline and the single change under test. Keep hardware, checkpoint, topology, graph mode, cache state, workload lengths and concurrency fixed unless one is the experiment variable. Warm up separately and record actual input/output token counts.

- For prefill, use short output and report TTFT. For decode, choose an output long enough to measure steady state and report TPOT and throughput. Record sample count and median or percentiles at each concurrency.
- Use device traces plus host timelines to distinguish operator cost, launch or dispatch gaps, collective wait, and extra kernels. Rank-local kernel percentages can motivate investigation. Verify the end-to-end effect independently.
- Prove the optimized path executed. Compare before/after latency and throughput on the same workload, then run a correctness check appropriate to the change.

Return the workload manifest, traces, before/after table, correctness evidence and remaining uncertainty.
