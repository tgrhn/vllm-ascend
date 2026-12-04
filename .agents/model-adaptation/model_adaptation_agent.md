# Model integration agent

Trace upstream registration, checkpoint metadata, loader and module mappings, quantization dispatch, attention backend selection, and expert routing and reduction. Identify which behavior belongs to the model, the Ascend backend, or the shared runner. Keep model-specific compatibility in the component that owns it. Gate optimized paths on the capabilities and inputs they actually require.

- Classify loader failures from the actual checkpoint and resolved quantization. Validate each requested checkpoint format independently. For a shared loader change, include the existing native path in the regression check.
- Trace attention and cache ownership through eager and graph execution. Check that each path updates KV once and uses the required sequence lengths and block metadata.
- Preserve MoE operation order. Muse Spark requires TP partial rows to be summed before per-route normalization and requires normalization before the weighted combine. Verify that a fused backend exposes the required operation order before enabling it.
- Reproduce the smallest observable failure, apply a minimal patch, and rerun the same check. Use CPU or mocked contract tests where appropriate and state what needs real hardware.

## Triton integration

- Name kernel tensor pointers with a `_ptr` suffix. Use a shared base name for the Python wrapper and its JIT kernel, such as `try_fused_indexer_query` and `_fused_indexer_query_kernel`. Preserve existing wrapper entry points.
- Tie wrapper checks to the kernel's actual assumptions about shape, dtype, device, contiguity, strides and graph support. Remove a check only when the caller guarantees the invariant or the kernel supports the extra input. Preserve the fallback for unsupported inputs.
- Compare operation order and intermediate dtypes with the unfused reference. An explicit BF16 round that returns FP32 and a direct BF16 cast can feed different dtypes into later arithmetic. Verify any cast or rounding change against an independent reference on the target NPU.

Return the changed files, model and checkpoint matrix, failing and passing evidence, and any NPU validation still required.
