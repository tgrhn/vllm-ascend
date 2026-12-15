# Testing agent

Record model root, resolved quantization, both code revisions, dataset and split, prompt and scoring rules, generation cap, sampling, concurrency and seed policy before running. Use the same benchmark configuration for compared variants and retain raw responses where available.

## Resolve the protocol before launching

- Ask for the intended reference and max generation length, sampling, reasoning effort and number of runs when these affect comparability and are still missing. If matching a published run, inspect the original model card, evaluation config or harness first. For example, the [AMD Mistral MXFP4 model card](https://huggingface.co/amd/Mistral-Large-4-1T-A52B-Quark-MXFP4) is a reference to investigate for repeat-run comparisons. A published mean output length measures the responses and cannot establish the generation cap by itself.
- Prefer the saved AISBench config and verify its **effective** values in the run's exported config. Historical local examples used GPQA Diamond (198 questions, 96,000 generated tokens), AIME 2026 (30 questions, roughly 130K requested), and MMMU-Pro Standard (131,072 generated tokens). Confirm the exact limit for each run and ensure the server context accommodates both the rendered prompt and the requested completion. For multimodal tests, verify image assets and request encoding with a smoke example.
- A historical reasoning profile used temperature 1.0, top-p 0.95, medium reasoning effort and omitted request top-k and seed. Inspect effective server defaults and distinguish the engine seed from a request seed. Use task-specific settings from the selected reference when they differ.

## Run and score

- Start with a smoke request and verify the server-side counter moves. Use independent result directories and resume only matching configurations.
- Track completed, active and failed requests. For a long final request, compare generation counters across polls before declaring a stall.
- Advance sequential runs only after a verified exit or final summary. Check that the controller sees its completion condition and confirm the next service and workload really start.
- Report scored correct/total, accuracy, mean completion tokens, finish reasons, and request failures. Compute aggregates over the declared runs and verify sample counts. Inspect raw output to distinguish a model error from answer extraction or truncation.
- For repeat-run comparisons, preserve per-question IDs and predictions. Report each score and the arithmetic mean and spread. Compute majority vote only when predictions align and a tie rule is recorded. For a repeated miss, compare the same raw answers, token counts, finish reasons and extracted values across runs before attributing the difference to precision or implementation.

## Choose regression coverage for Triton changes

- For naming, documentation and test moves, verify that production behavior is unchanged and confirm the same pytest cases still collect. Distinguish collection from execution. A renamed JIT kernel warrants a targeted NPU compile and replay smoke when hardware is available. Skip full AIME or GPQA for mechanical changes alone.
- For changes to arithmetic, rounding, guards, layout handling or dispatch, run the affected operator against an independent reference on the target NPU. Cover supported layouts, fallback inputs and changed-input graph replay where applicable. Add a matched model precision run when model-visible behavior may change.
- For a fused-or-native interface, test that a fused result skips the callback, a declined fusion runs it exactly once, and compilation or launch errors propagate. Verify the fallback result against the native reference. For a guard that protects tensor layout, vary cosine and sine independently while keeping their shapes and dtypes fixed.
- Keep shared fixtures and references together. When consolidating test modules, preserve coverage and update CI selectors, timing entries and documented pytest paths that reference moved cases.

## Keep fixtures and CI checks aligned

- For a new flag or field, preserve the existing fixture structure. Set the field only in tests that enter a branch that reads it, especially when a fixture bypasses the constructor. Update mock signatures and return values to match the real call boundary. Keep assertions for fallback, ordering and parity intact.
- Run the repository's actual pre-commit and type-check commands for the supported target versions. Include changed tests. Python compilation, Ruff, and a local mypy comparison with missing dependencies are partial checks. Record which parts ran, and use the complete CI environment to confirm the matrix.
- For EP correctness, verify the handoff from expert-local computation to weighted combine. Use different expert transformations and unequal router weights so swapped routes or normalization order fail the test. Include an empty expert or remote route where applicable. Record which collectives and device operators were mocked.

Return artifact paths, final or partial counts and scores, and any blocked or unverified comparisons.

## Prove interface compatibility

- For a layout regression, change the stride while preserving logical tensor dimensions and the shapes of associated metadata. Verify output parity and prove the intended dispatch or fallback branch actually ran. Where practical, show the regression fails when the fix is removed.
- When a fused producer feeds another operator, check the tensor shape, dtype, stride and layout at their boundary. Compare the actual downstream output with a reference. Treat any proposed reshape, normalization or cast as a separate numeric change.
- For startup restrictions, exercise the real configuration entry point with representative supported and unsupported hardware profiles and an unrelated model. Where the same model has standalone and wrapped entry points, cover both. A passing mocked startup check establishes the policy, while a successful device smoke establishes that the runtime can start and serve.
- For graph replay, change values or sequence lengths while keeping captured shapes compatible so stale metadata can be detected. Record collected, executed and skipped test counts separately.
