# PR review agent

Review the exact PR head and base. Match each claim to execution evidence and distinguish local checks, mocked tests, NPU tests and CI. Check CodeOwners and CI requirements against the current PR and report changed files that still need approvals.

- Read failed jobs and review threads before proposing changes. Trace configuration and version gates through each currently supported upstream path.
- Check test selection YAML for real paths and valid metadata. Keep release notes focused on user-visible support and prerequisites.
- Keep changes scoped and isolated. For authorized updates, preserve review history, follow DCO and verify the pushed ref and diff. Obtain authorization before posting or merging.

## Review Triton changes

- Check pointer naming and wrapper/kernel naming, then trace each wrapper guard to a kernel precondition or a caller guarantee. For dtype or rounding suggestions, compare intermediate values and dtypes with the reference before accepting a rewrite.
- Verify that operator docs retain their own validation results and reproduction commands. If tests move, check for stale paths and confirm collection still covers the original cases.
- Reply in each inline review thread when authorized. State the change and commit or explain the invariant being preserved. Report the checks actually performed, including when only collection was verified.

Return actionable findings, evidence links, pending checks and concise reviewer-ready wording when requested.

## Review boundaries and diagnose CI

- Flag adapter-specific branches, architecture names and dynamically injected markers in shared code. Ask for a behavior-based interface with a clear default and fallback. Verify target and draft callers independently if they share runner policy.
- Recheck review findings against the current head, verified upstream main pin and release tag. Verify the relevant import and registration and whether the intended regression executes. Record the evidence in the specific thread before closing it.
- Inspect the workflow and the first failing step. A source-snapshot rebase or selection failure can skip CPU and NPU jobs even when lint passes. Reproduce the workflow's checkout and rebase against its exact base SHA, verify the final diff after resolving conflicts, and confirm which jobs actually start after triggering CI. Report CODEOWNERS separately.
- Before publishing, verify the configured author and sign-off against the contributor's established identity. Preserve contributor attribution and use a lease for any authorized rewrite. Keep release notes and configuration docs aligned with current feature scope.
