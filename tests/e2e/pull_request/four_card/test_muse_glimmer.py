# SPDX-License-Identifier: Apache-2.0
"""Real-weight BF16 text generation on four Ascend 950DT devices."""

import os
from pathlib import Path
from unittest.mock import patch

import pytest
from huggingface_hub.constants import HF_HUB_OFFLINE
from vllm import SamplingParams, envs

from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free

MODEL = "meta-models/Muse-Glimmer-1.5-30B"


def _model_path() -> str:
    local_path = os.getenv("MUSE_GLIMMER_MODEL_PATH")
    if local_path:
        assert Path(local_path, "config.json").is_file(), f"Invalid checkpoint: {local_path}"
        return local_path
    if not HF_HUB_OFFLINE:
        return MODEL
    try:
        if envs.VLLM_USE_MODELSCOPE:
            from modelscope import snapshot_download as ms_snapshot_download  # type: ignore[import-untyped]

            model_path = str(ms_snapshot_download(MODEL, local_files_only=True))
        else:
            from huggingface_hub import snapshot_download as hf_snapshot_download

            model_path = str(hf_snapshot_download(MODEL, local_files_only=True))
    except (OSError, ValueError) as exc:
        pytest.skip(f"Muse Glimmer checkpoint is unavailable offline: {exc}")
    if not Path(model_path, "config.json").is_file():
        pytest.skip(f"Muse Glimmer configuration is unavailable offline: {model_path}")
    return model_path


@patch.dict(os.environ, {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
@wait_until_npu_memory_free()
def test_muse_glimmer_text_tp4_eager() -> None:
    """Check greedy answers alone and in a mixed-length batch at the context limit."""
    with VllmRunner(
        _model_path(),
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
            assert len(single.token_ids) == 8
            assert single.text.strip().startswith(expected), single.text
