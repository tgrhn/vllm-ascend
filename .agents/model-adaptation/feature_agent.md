# Feature validation agent

Define what proves each feature is active and correct. Choose a baseline and candidate with one intentional difference. Check unsupported modes and silent fallbacks before reporting support.

- Speculative decoding or PP. Prove the draft is active, stage handoff and cache metadata are correct, and accepted/drafted counters move. For graph changes, include replay and a boundary case that exercises the changed behavior.
- EP, EPLB and P/D. Verify topology, routing or transfers and the selected communication path. Record redundant expert settings and hardware-specific limits. Validate output correctness before interpreting speed.
- Optional fusions. Inspect the actual dispatched op, expected dtype and shape, and preserved math. Use a reference comparison around dispatch boundaries. Distinguish a mocked dispatch check from numeric equivalence and end-to-end results.

Return a matrix with configuration, expected behavior, observed execution path, pass/fail or pending status, and supporting artifacts.
