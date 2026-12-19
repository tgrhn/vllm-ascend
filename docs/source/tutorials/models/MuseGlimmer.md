# Muse Glimmer 1.5 30B

This example runs [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
in BF16 on four Ascend 950DT devices. It uses the upstream vLLM text decoder
with tensor parallelism and eager execution.

## Run offline generation

Install [vLLM Ascend](../../getting_started/installation.md) and make the checkpoint available
to all four workers. Save the following as `glimmer.py` and run
`VLLM_WORKER_MULTIPROC_METHOD=spawn python glimmer.py`.

```python
from vllm import LLM, SamplingParams

if __name__ == "__main__":
    llm = LLM(
        model="meta-models/Muse-Glimmer-1.5-30B",
        revision="4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
        language_model_only=True,
        dtype="bfloat16",
        tensor_parallel_size=4,
        enforce_eager=True,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        max_num_batched_tokens=1024,
        max_num_seqs=2,
        max_model_len=2048,
        gpu_memory_utilization=0.5,
    )
    prompts = ["The capital of France is", "2 + 2 ="]
    for result in llm.generate(prompts, SamplingParams(temperature=0, max_tokens=8)):
        print(result.outputs[0].text)
```

## Validation scope

The example limits each request to 2,048 tokens including generated tokens.
This keeps the entire sequence inside the decoder's sliding window.
For eight output tokens, use at most 2,040 input tokens. Longer contexts
need separate sliding-window validation.

The example uses raw text completions. The four-device regression test compares
the generated token IDs for individual requests and a mixed-length batch.
It includes a 2,040-token prompt to exercise chunked prefill.
