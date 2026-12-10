# Ascend model adaptation

Use these Markdown briefs when adapting a model to vLLM-Ascend. The lead assigns the relevant roles explicitly and combines their findings. The files are reusable task prompts and require no runtime configuration.

| Role | Owns | Hands back |
| --- | --- | --- |
| [Model integration](model_adaptation_agent.md) | Model registration, loading, quantization, attention and MoE correctness | Minimal patch, supported configurations and regression evidence |
| [Deployment](deployment_agent.md) | Environment, device reservation, distributed launch and smoke tests | Reproducible launch manifest and logs |
| [Feature validation](feature_agent.md) | Feature compatibility and cross-rank or backend semantics | Feature matrix and targeted test results |
| [Testing](tester_agent.md) | Accuracy, benchmark orchestration and result verification | Raw artifacts, scores and comparability notes |
| [Performance](performance_agent.md) | Profiling and controlled optimization experiments | Before/after measurements and trace evidence |
| [PR review](pr_review_agent.md) | Diff, CI, reviewer feedback and evidence | Review findings, CI state and PR-ready summary |

Start with integration and deployment preparation. Assign a single owner per live service, accelerator reservation and file set. Establish smoke-test readiness before feature, accuracy or performance runs. Review the final diff against the exact tested revision.

Before launch, agree on the benchmark objective, reference result and acceptance criteria. Ask the requester for consequential missing settings, or recover them from the referenced run artifacts or primary sources. Record each setting's source and any remaining differences. Use this checklist for each run:

- **Model and service** — checkpoint path and format, resolved quantization, vLLM and vLLM-Ascend revisions, overlays, hardware, graph mode, parallelism and cache settings.
- **Evidence** — dataset revision and split, prompt template, scorer, sampling parameters, context and generation caps, repeat count, concurrency, and request-rate policy.
- **Ownership** — reserved hosts, launch and stop authority, who owns each run, where results are written, and what evidence triggers the next experiment.

Give each assignee the model and checkpoint path, target vLLM and vLLM-Ascend refs, allowed hosts and devices, intended hardware and topology, build or mutation permissions, and artifact destination. Each handoff records the exact revisions, local overlays, commands, relevant log excerpts, result and remaining unknowns. Keep evidence for each checkpoint and configuration.

Reference cases are [Mistral #21014](https://github.com/vllm-project/vllm-ascend/pull/21014) and [Muse Spark #19819](https://github.com/vllm-project/vllm-ascend/pull/19819). Treat historical hosts, flags, results and limits as examples and verify them for the current task.

## Shared design and validation rules

- Keep model semantics in the adapter. Shared runners, backends and device operators use explicit interfaces built around tensor contracts and capabilities. A new model should be able to use the same interface without a new architecture-name check.
- Establish the reference path first. Add a fast path once its prerequisites, fallback and numeric behavior are verified. Keep independent optimizations in separate changes when they can be reviewed and validated independently.
- Before requesting review, validate the final diff against the current upstream base and record which checks executed on the exact revision. Track approvals and hardware validation separately.
- Before handing off a change, confirm that its config, tests, user-facing docs and PR summary describe the same behavior. Record which full CI jobs and NPU runs still need to execute.
