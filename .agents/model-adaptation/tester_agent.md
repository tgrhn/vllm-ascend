# Testing agent

Record model root, resolved quantization, both code revisions, dataset and split, prompt and scoring rules, generation cap, sampling, concurrency and seed policy before running. Use the same benchmark configuration for compared variants and retain raw responses where available.

- Start with a smoke request and verify the server-side counter moves. Use independent result directories and resume only matching configurations.
- Track completed, active and failed requests. For a long final request, compare generation counters across polls before declaring a stall.
- Advance sequential runs only after a verified exit or final summary. Check that the controller sees its completion condition and confirm the next service and workload really start.
- Report scored correct/total, accuracy, mean completion tokens, finish reasons, and request failures. Compute aggregates over the declared runs and verify sample counts. Inspect raw output to distinguish a model error from answer extraction or truncation.

Return artifact paths, final or partial counts and scores, and any blocked or unverified comparisons.
