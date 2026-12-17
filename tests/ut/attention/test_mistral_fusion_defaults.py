# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise production fusion selection without loading NPU dependencies."""

import ast
import sys
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.device import device_op
from vllm_ascend.device.mla_config import IndexerQueryConfig, MLAKeyConfig, MLAQueryConfig, SSMaxParams

ROOT = Path(__file__).resolve().parents[3]


class GraphMode(Enum):
    NONE = 0
    PIECEWISE = 1
    FULL = 2


def load_method(relative, class_name, method_name, scope):
    tree = ast.parse((ROOT / relative).read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == method_name)
    module = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
    exec(compile(module, str(ROOT / relative), "exec"), scope)
    return scope[method_name]


@pytest.mark.parametrize(
    "overrides,eligible",
    [
        ({}, True),
        ({"mode": GraphMode.NONE}, False),
        ({"mode": GraphMode.PIECEWISE}, False),
        ({"prefills": 1}, False),
        ({"decode_tokens": 0}, False),
        ({"use_rope": False}, False),
        ({"use_rope": None}, False),
        ({"latent_dim": 256}, False),
        ({"rope_dim": 32}, False),
        ({"cache_dtype": torch.int8}, False),
    ],
)
def test_key_fusion_dispatch(monkeypatch, overrides, eligible):
    mode = overrides.get("mode", GraphMode.FULL)
    rank = overrides.get("latent_dim", 512)
    dim = overrides.get("rope_dim", 64)
    kv = torch.zeros(2, 1, 1, rank + dim, dtype=torch.bfloat16)
    table = torch.ones(2, 1, 1, dim, dtype=kv.dtype)
    kernel = Mock(return_value=table)
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.ops.triton.mistral.mla_k_rope", SimpleNamespace(try_slice_k_rope=kernel)
    )
    monkeypatch.setattr(device_op, "get_forward_context", lambda: SimpleNamespace(cudagraph_runtime_mode=mode))
    monkeypatch.setattr(device_op, "CUDAGraphMode", GraphMode)
    monkeypatch.setattr(device_op.torch_npu, "npu_interleave_rope", lambda x, *_: x, raising=False)
    from vllm_ascend.attention import sfa_v1

    monkeypatch.setattr(sfa_v1, "DeviceOperator", device_op.A5DeviceAdaptor)
    monkeypatch.setattr(device_op.torch_npu, "npu_rms_norm", lambda x, *a, **kw: (x.contiguous(), None), raising=False)
    monkeypatch.setattr(
        device_op.torch_npu,
        "npu_dynamic_block_quant",
        lambda x, **kw: (x.to(kw["dst_type"]), torch.ones(2, 1, rank // 128)),
        raising=False,
    )
    impl = SimpleNamespace(
        kv_lora_rank=rank,
        qk_rope_head_dim=dim,
        num_kv_heads=1,
        enable_sparse_sfa_c8=True,
        enable_sparse_sfa_turboquant=False,
        kv_a_layernorm=SimpleNamespace(weight=torch.ones(rank), variance_epsilon=1e-5),
        c8_cache_dtype=overrides.get("cache_dtype", torch.float8_e4m3fn),
        sfa_qsfa_tile_size=128,
        mla_key_config=MLAKeyConfig(
            rank, overrides.get("cache_dtype", torch.float8_e4m3fn), mistral_rope=bool(overrides.get("use_rope", True))
        ),
        use_rope=overrides.get("use_rope") is not False,
    )
    metadata = SimpleNamespace(
        num_prefills=overrides.get("prefills", 0), num_decode_tokens=overrides.get("decode_tokens", 1)
    )
    result, _, _ = sfa_v1.AscendSFAImpl._exec_kv_local(impl, kv, table, table, (), torch.zeros(2), metadata)
    assert kernel.call_count == int(eligible)
    torch.testing.assert_close(result.view(kv.dtype), table if eligible else kv[..., rank:])


@pytest.mark.parametrize("use_rope,shares_kv", [(True, False), (False, False), (True, True)])
def test_mistral_native_inputs(use_rope, shares_kv):
    prepare = load_method(
        "vllm_ascend/models/mistral_large4/model.py",
        "AscendMistralMLAAttention",
        "_prepare_sfa_inputs",
        {"torch": torch},
    )
    hidden_states = torch.ones(2, 4)
    projected = torch.ones(2, 576 if use_rope else 512)
    adapter = SimpleNamespace(
        spec=SimpleNamespace(use_rope=use_rope, shares_kv=shares_kv),
        kv_a_proj_with_mqa=Mock(return_value=(projected, None)),
        qk_rope_head_dim=64,
    )
    query_input, kv_input = prepare(adapter, hidden_states)
    assert query_input is hidden_states
    if shares_kv:
        assert kv_input is None
        adapter.kv_a_proj_with_mqa.assert_not_called()
    else:
        adapter.kv_a_proj_with_mqa.assert_called_once_with(hidden_states)
        if use_rope:
            assert kv_input is projected
        else:
            torch.testing.assert_close(kv_input, torch.cat((projected, torch.zeros(2, 64)), dim=-1))


@pytest.mark.parametrize(
    "dcp,pcp,sparse,cache_dtype,rope_dim,ssmax_kind,expected",
    [
        (1, False, True, torch.float8_e4m3fn, 64, "plain", True),
        (2, False, True, torch.float8_e4m3fn, 64, "plain", False),
        (1, True, True, torch.float8_e4m3fn, 64, "plain", False),
        (1, False, False, torch.float8_e4m3fn, 64, "plain", False),
        (1, False, True, torch.bfloat16, 64, "plain", False),
        (1, False, True, torch.float8_e4m3fn, 32, "plain", False),
        (1, False, True, torch.float8_e4m3fn, 64, "none", False),
        (1, False, True, torch.float8_e4m3fn, 64, "fused", False),
    ],
)
def test_indexer_default_preserves_existing_eligibility(
    monkeypatch, dcp, pcp, sparse, cache_dtype, rope_dim, ssmax_kind, expected
):
    kernel = Mock(return_value=None)
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.ops.triton.mistral.indexer_q", SimpleNamespace(try_fused_indexer_query=kernel)
    )
    monkeypatch.setattr(device_op, "apply_indexer_rope", lambda x, *a, **kw: x + 1)
    q = torch.ones(3, 32, 128)
    weights = torch.ones(3, 32)
    scale = None if ssmax_kind == "none" else torch.ones(32)
    config = IndexerQueryConfig(
        rope_dim, cache_dtype if sparse else None, context_parallel=pcp or dcp > 1, ssmax_fused=ssmax_kind == "fused"
    )
    params = SSMaxParams(torch.ones(3), scale, scale) if scale is not None else None
    actual, returned = device_op.A5DeviceAdaptor.mistral_indexer_query(q, weights, q, q, params, config)
    assert kernel.call_count == int(expected)
    assert returned is weights
    torch.testing.assert_close(actual, q + (1 if scale is None else 2))


@pytest.mark.parametrize("module", ["mla_q", "mla_k_rope", "indexer_q"])
def test_mistral_device_operator_dispatch(monkeypatch, module):
    q = torch.ones(2, 32, 128)
    logs = torch.ones(2)
    scale = torch.ones(32)
    table = torch.ones(2, 1, 1, 64)
    weights = torch.ones(2, 32)
    monkeypatch.setattr(
        device_op, "get_forward_context", lambda: SimpleNamespace(cudagraph_runtime_mode=GraphMode.FULL)
    )
    monkeypatch.setattr(device_op, "CUDAGraphMode", GraphMode)
    monkeypatch.setattr(device_op.torch_npu, "npu_interleave_rope", lambda x, *_: x + 1, raising=False)
    monkeypatch.setattr(device_op, "apply_indexer_rope", lambda x, *a, **kw: x + 1)
    params = SSMaxParams(logs, scale, scale)
    if module == "mla_q":
        method, wrapper = "mistral_mla_query", "try_ssmax_split_rope"
        kernel_args = (q, logs, scale, scale, table, table)
        args = (q, table, table, params, MLAQueryConfig(64, use_rope=True))
        opts = dict(decode_only=True)
        expected = (torch.full_like(q[..., :64], 2), torch.full_like(q[..., :64], 4))
    elif module == "mla_k_rope":
        method, wrapper = "mla_key_rope", "try_slice_k_rope"
        kernel_args = (torch.zeros(2, 1, 1, 576), table, table)
        args = (*kernel_args, MLAKeyConfig(512, torch.float8_e4m3fn, mistral_rope=True))
        opts = dict(decode_only=True)
        expected = table
    else:
        method, wrapper = "mistral_indexer_query", "try_fused_indexer_query"
        kernel_args = (q, weights, logs, scale, scale, table, table)
        args = (
            q,
            weights,
            table,
            table,
            params,
            IndexerQueryConfig(64, torch.float8_e4m3fn, context_parallel=False, ssmax_fused=False),
        )
        opts = {}
        expected = (q * 3, weights)

    fused = object()
    kernel = Mock(side_effect=[fused, None, RuntimeError("kernel failed")])
    monkeypatch.setitem(sys.modules, f"vllm_ascend.ops.triton.mistral.{module}", SimpleNamespace(**{wrapper: kernel}))
    for adaptor in (device_op.BaseDeviceAdaptor, device_op.Ascend310PDeviceAdaptor):
        torch.testing.assert_close(getattr(adaptor, method)(args[0].clone(), *args[1:], **opts), expected)
    kernel.assert_not_called()
    execute = getattr(device_op.A5DeviceAdaptor, method)
    if module == "indexer_q":
        torch.testing.assert_close(execute(q, None, *args[2:], **opts), (q * 3, None))
        kernel.assert_not_called()
    assert execute(*args, **opts) is fused
    kernel.assert_called_once_with(*kernel_args)
    torch.testing.assert_close(execute(*args, **opts), expected)
    with pytest.raises(RuntimeError, match="kernel failed"):
        execute(*args, **opts)


@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("rope_dim", [0, 4])
def test_indexer_scale_before_interleaved_rotation(monkeypatch, weighted, rope_dim):
    from vllm_ascend.ops import indexer_rope

    monkeypatch.setattr(indexer_rope, "HAS_TRITON", False)

    def rotate(x, cos, sin):
        return torch.cat((-x[..., 1::2], x[..., ::2]), dim=-1)

    monkeypatch.setattr(indexer_rope.torch_npu, "npu_interleave_rope", rotate, raising=False)
    q = torch.arange(24).reshape(2, 2, 6).bfloat16()
    scores = torch.ones(2, 8)[:, -2:] if weighted else None
    logs, slope, bias = torch.tensor([0.7, 1.1]), torch.tensor([0.3, 1.3]), torch.tensor([1.1, -0.2])
    table = torch.zeros(2, 1, 1, 4)
    config = IndexerQueryConfig(rope_dim, torch.float8_e4m3fn, context_parallel=False, ssmax_fused=False)
    result, packed = device_op.A5DeviceAdaptor.mistral_indexer_query(
        q, scores, table, table, SSMaxParams(logs, slope, bias), config
    )
    expected = q * (logs.bfloat16()[:, None] * slope.bfloat16() + bias.bfloat16()).unsqueeze(-1)
    if rope_dim:
        expected[..., :4] = expected[..., [1, 0, 3, 2]] * torch.tensor([-1, 1, -1, 1])
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert packed is scores


@pytest.mark.parametrize("use_rope", [True, False])
@pytest.mark.parametrize("width", [96, 128])
def test_missing_tables_do_not_imply_nope(use_rope, width):
    q = torch.arange(2 * width).reshape(2, 1, width).bfloat16()
    config = MLAQueryConfig(64, use_rope=use_rope)
    content, pe = device_op.BaseDeviceAdaptor.mistral_mla_query(q, None, None, None, config, decode_only=False)
    torch.testing.assert_close(content, q[..., :-64] if use_rope else q)
    torch.testing.assert_close(pe, q[..., -64:] if use_rope else torch.zeros_like(q[..., -64:]))
