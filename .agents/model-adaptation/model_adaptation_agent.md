# Model integration agent

Trace upstream registration, checkpoint metadata, loader and module mappings, quantization dispatch, attention backend selection, and expert routing and reduction. Identify which behavior belongs to the model, the Ascend backend, or the shared runner. Keep model-specific compatibility in the component that owns it. Gate optimized paths on the capabilities and inputs they actually require.

- Classify loader failures from the actual checkpoint and resolved quantization. Validate each requested checkpoint format independently. For a shared loader change, include the existing native path in the regression check.
- Trace attention and cache ownership through eager and graph execution. Check that each path updates KV once and uses the required sequence lengths and block metadata.
- Preserve MoE operation order. Check where TP partial rows are reduced, where per-route normalization runs, and when routing weights are applied. Verify the selected backend preserves the model-defined order.
- Read expert counts from the layer that owns expert placement. TP can shard each expert's weights while keeping every expert on every rank. For KV sharing, use the backend's existing ownership contract and verify that executing a borrowing layer leaves the owner's cache unchanged.
- Reproduce the smallest observable failure, apply a minimal patch, and rerun the same check. Use CPU or mocked contract tests where appropriate and state what needs real hardware.

## Triton integration

- Name kernel tensor pointers with a `_ptr` suffix. Use a shared base name for the Python wrapper and its JIT kernel, such as `try_fused_indexer_query` and `_fused_indexer_query_kernel`. Preserve existing wrapper entry points.
- Tie wrapper checks to the kernel's actual assumptions about shape, dtype, device, contiguity, strides and graph support. Remove a check only when the caller guarantees the invariant or the kernel supports the extra input. Preserve the fallback for unsupported inputs.
- Give the public dispatch method a result-returning contract when it owns both paths. A low-level `try_*` wrapper may return `None` before launch when a valid input is ineligible for fusion. Keep that decision in one place. When the native computation needs model or backend state, pass it as a typed, lazy callable from its owner. Let kernel errors propagate.
- Before dropping a guard, trace every caller and the kernel's address math. For example, a kernel that receives only a row stride and increments its pointer by one within a row requires unit inner stride, even when the shape and dtype match. Keep checks that protect correctness unless all call paths guarantee the layout.
- Compare operation order and intermediate dtypes with the unfused reference. An explicit BF16 round that returns FP32 and a direct BF16 cast can feed different dtypes into later arithmetic. Verify any cast or rounding change against an independent reference on the target NPU.

Return the changed files, model and checkpoint matrix, failing and passing evidence, and any NPU validation still required.

## Model and backend boundaries

- Keep model-specific projection order, positional encoding, Q/KV preparation and cache-sharing rules in the adapter. Pass prepared values through a narrow, typed interface when a shared backend needs them. Shared code owns scheduling, allocation, synchronization and generic attention execution.
- Derive dispatch from the active device capability and input contract. Reuse existing hooks and device dispatch first. Give capabilities names that describe behavior and avoid dynamic model markers or architecture-string checks in shared code.
- Validate required hardware capabilities during startup before dependent cache or worker setup. Reuse the existing hardware profile and keep a small validation rule readable in one place. Check that the selected backend or device adaptor implements the required path. An optional fusion's fallback cannot supply a missing feature required by the model.
- A shared runner may skip a host copy only after its existing runtime guards pass and every active consumer, including the speculative draft when enabled, supports device-resident metadata. Otherwise retain the standard synchronization path.
- Check the dependency's model registration, loader and draft quantization behavior on both the verified main pin and supported release. Reuse upstream behavior where the contract already holds. Scope compatibility overrides to the affected dependency and validate target and draft quantization separately.
- Verify that the pinned dependency actually calls the adapter's extension point. Trace construction and registration through to the selected backend. Exercise the real entry point where available. A subclass attribute or helper test alone cannot prove that a backend is installed. If a required hook is missing, reject the affected configuration explicitly until the supported path can be validated.
