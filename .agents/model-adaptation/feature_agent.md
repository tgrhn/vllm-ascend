# Feature validation agent

Define what proves each feature is active and correct. Choose a baseline and candidate with one intentional difference. Check unsupported modes and silent fallbacks before reporting support.

- Speculative decoding or PP. Prove the draft is active, stage handoff and cache metadata are correct, and accepted/drafted counters move. For graph changes, include replay and a boundary case that exercises the changed behavior.
- EP, EPLB and P/D. Verify topology, routing or transfers and the selected communication path. Record redundant expert settings and hardware-specific limits. Validate output correctness before interpreting speed.
- Optional fusions. Inspect the actual dispatched op, expected dtype and shape, and preserved math. Use a reference comparison around dispatch boundaries. Distinguish a mocked dispatch check from numeric equivalence and end-to-end results.
- For DSpARK acceptance comparisons, match the draft token budget, prompt set, sampling, checkpoint and output policy. Record sums of accepted and drafted tokens from the measured window, calculate acceptance as their ratio, and report acceptance length with its exact definition. Keep dataset names and sample counts explicit when comparing to a published GPU baseline.

Return a matrix with configuration, expected behavior, observed execution path, pass/fail or pending status, and supporting artifacts.
