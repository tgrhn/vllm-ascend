# SPDX-License-Identifier: Apache-2.0
"""Real-weight BF16 text generation on four Ascend 950DT devices."""

import os
from unittest.mock import patch

from vllm import SamplingParams

from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free

MODEL = "meta-models/Muse-Glimmer-1.5-30B"
REVISION = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"


@patch.dict(os.environ, {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
@wait_until_npu_memory_free()
def test_muse_glimmer_text_tp4_eager() -> None:
    """Compare greedy completions alone and in a mixed-length batch at the context limit."""
    with VllmRunner(
        os.getenv("MUSE_GLIMMER_MODEL_PATH", MODEL),
        revision=REVISION,
        language_model_only=True,
        tensor_parallel_size=4,
        dtype="bfloat16",
        enforce_eager=True,
        block_size=128,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        max_num_batched_tokens=1024,
        max_num_seqs=2,
        max_model_len=2048,
        gpu_memory_utilization=0.5,
    ) as runner:
        llm = runner.model
        tokenizer = llm.get_tokenizer()
        params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)
        # Force chunked prefill and leave exactly eight positions for decode.
        suffix = tokenizer.encode("\nThe capital of France is", add_special_tokens=False)
        prefix = tokenizer.encode("This is a short sentence. " * 400, add_special_tokens=False)
        long_ids = prefix[: 2040 - len(suffix)] + suffix
        assert len(long_ids) == 2040
        prompts = [{"prompt_token_ids": long_ids}, {"prompt_token_ids": tokenizer.encode("2 + 2 =")}]
        batch = llm.generate(prompts, params, use_tqdm=False)
        for prompt, result, expected in zip(prompts, batch, ("Paris", "4"), strict=True):
            single = llm.generate([prompt], params, use_tqdm=False)[0].outputs[0]
            output = result.outputs[0]
            assert len(output.token_ids) == 8
            assert output.text.strip().startswith(expected), output.text
            assert output.token_ids == single.token_ids
