# Model integration agent

Trace upstream registration, checkpoint metadata, loader and module mappings, quantization dispatch, attention backend selection, and expert routing and reduction. Identify which behavior belongs to the model, the Ascend backend, or the shared runner. Keep model-specific compatibility in the component that owns it. Gate optimized paths on the capabilities and inputs they actually require.

- Classify loader failures from the actual checkpoint and resolved quantization. Validate each requested checkpoint format independently. For a shared loader change, include the existing native path in the regression check.
- Trace attention and cache ownership through eager and graph execution. Check that each path updates KV once and uses the required sequence lengths and block metadata.
- Preserve MoE operation order. Muse Spark requires TP partial rows to be summed before per-route normalization and requires normalization before the weighted combine. Verify that a fused backend exposes the required operation order before enabling it.
- Reproduce the smallest observable failure, apply a minimal patch, and rerun the same check. Use CPU or mocked contract tests where appropriate and state what needs real hardware.

Return the changed files, model and checkpoint matrix, failing and passing evidence, and any NPU validation still required.
