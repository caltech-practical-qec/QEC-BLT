"""
`runtime.load_weights` prepares the weights the forward pass reads.

Every `nn.Linear` is cast to the run dtype once; q/k/v(/gate) and SwiGLU w1/w3 are
concatenated in non-persistent buffers. The checkpoint layout, the float32 norms and
residual stream, and the decode stay unchanged.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from ml_fixtures import (
    CPU,
    MULTI_BLOCK_CODE,
    TINY,
    code_path,
    full_shot_checkpoint,
    full_shot_config,
    full_shot_context,
    full_shot_model,
    joint_window_config,
    window_checkpoint,
    window_config,
    window_context,
    window_model,
)

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from qec_atom.codes import CSSCode  # noqa: E402

from ml_decoder.full_shot import MLFullShotDecoder  # noqa: E402
from ml_decoder.models.attn_lp_decoder.transformer_block import (  # noqa: E402
    TransformerBlock,
)
from ml_decoder.models.common.feed_forward import SwiGLUFFN  # noqa: E402
from ml_decoder.runtime import autocast, load_weights, upload  # noqa: E402

CPU_BF16 = dataclasses.replace(CPU, autocast_bf16=True)
PLAIN = dataclasses.replace(TINY, activation="GELU", gated_attn=False)


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    path = code_path(MULTI_BLOCK_CODE)
    context = full_shot_context(CSSCode.load(path), "Z", 4, 2)
    return path, context, tmp_path_factory.mktemp("ckpt")


def _checkpoint_layout(checkpoint) -> list[tuple[str, tuple[int, ...]]]:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    return sorted((k, tuple(v.shape)) for k, v in state["model_state_dict"].items())


def _model_layout(model: nn.Module) -> list[tuple[str, tuple[int, ...]]]:
    return sorted((k, tuple(v.shape)) for k, v in model.state_dict().items())


def _loaded_full(full, runtime, settings=TINY) -> nn.Module:
    path, context, directory = full
    checkpoint = full_shot_checkpoint(
        path, context, directory, settings=settings, fix_readout_gauge=None
    )
    return load_weights(
        full_shot_model(path, context, settings), checkpoint, runtime, False
    )


@pytest.mark.parametrize("runtime", [CPU, CPU_BF16], ids=["float32", "bf16"])
def test_load_keeps_the_full_shot_state_dict_layout(full, runtime):
    path, context, directory = full
    checkpoint = full_shot_checkpoint(path, context, directory)

    model = load_weights(full_shot_model(path, context), checkpoint, runtime, False)

    assert _model_layout(model) == _checkpoint_layout(checkpoint)


def test_load_keeps_the_window_state_dict_layout(tmp_path):
    path = code_path(MULTI_BLOCK_CODE)
    context = window_context(full_shot_context(CSSCode.load(path), "Z", 8, 2), 40)
    config = window_config(path, path)
    checkpoint = window_checkpoint(config, context, tmp_path)

    model = load_weights(window_model(config, context), checkpoint, CPU_BF16, False)

    assert _model_layout(model) == _checkpoint_layout(checkpoint)
    assert any(isinstance(m, TransformerBlock) for m in model.modules())


def test_load_keeps_the_joint_window_state_dict_layout(tmp_path):
    path = code_path(MULTI_BLOCK_CODE)
    context = window_context(full_shot_context(CSSCode.load(path), "Z", 8, 2), 40)
    config = joint_window_config(path, path)
    checkpoint = window_checkpoint(config, context, tmp_path)

    model = load_weights(window_model(config, context), checkpoint, CPU_BF16, False)

    layout = _model_layout(model)
    assert layout == _checkpoint_layout(checkpoint)
    heads = {"obs_norm.weight", "obs_head.weight", "obs_head.bias"}
    names = {name for name, _ in layout}
    assert heads <= names
    assert all(n.startswith("joint_model.") for n in names - heads)


@pytest.mark.parametrize(
    ("runtime", "dtype"),
    [(CPU, torch.float32), (CPU_BF16, torch.bfloat16)],
    ids=["float32", "bf16"],
)
@pytest.mark.parametrize("settings", [TINY, PLAIN], ids=["swiglu_gated", "plain"])
def test_fused_buffers_are_the_cast_parameters_concatenated(
    full, runtime, dtype, settings
):
    model = _loaded_full(full, runtime, settings)

    for block in (m for m in model.modules() if isinstance(m, TransformerBlock)):
        rows = [block.q_proj, block.k_proj, block.v_proj]
        if settings.gated_attn:
            rows.append(block.gate_proj)
        expected = torch.cat([linear.weight for linear in rows])
        assert block.in_proj_weight.dtype == dtype
        assert torch.equal(block.in_proj_weight, expected)
    ffns = [m for m in model.modules() if isinstance(m, SwiGLUFFN)]
    assert bool(ffns) == (settings.activation == "SwiGLU")
    for ffn in ffns:
        assert ffn.w13_weight.dtype == ffn.w13_bias.dtype == dtype
        assert torch.equal(ffn.w13_weight, torch.cat([ffn.w1.weight, ffn.w3.weight]))
        assert torch.equal(ffn.w13_bias, torch.cat([ffn.w1.bias, ffn.w3.bias]))


def test_fused_buffers_round_the_checkpoint_weights_once(full):
    path, context, directory = full
    checkpoint = full_shot_checkpoint(path, context, directory)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = state["model_state_dict"]

    model = _loaded_full(full, CPU_BF16)

    block = model.blocks[0]
    names = ("q_proj", "k_proj", "v_proj", "gate_proj")
    expected = torch.cat([state[f"blocks.0.{n}.weight"] for n in names])
    assert torch.equal(block.in_proj_weight, expected.to(torch.bfloat16))


@pytest.mark.parametrize(
    ("runtime", "linear_dtype"),
    [(CPU, torch.float32), (CPU_BF16, torch.bfloat16)],
    ids=["float32", "bf16"],
)
def test_only_the_linears_take_the_run_dtype(full, runtime, linear_dtype):
    model = _loaded_full(full, runtime)

    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    norms = [m for m in model.modules() if isinstance(m, nn.RMSNorm)]
    assert linears and norms
    assert {p.dtype for m in linears for p in m.parameters()} == {linear_dtype}
    assert {m.weight.dtype for m in norms} == {torch.float32}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_the_residual_stream_stays_float32_under_cuda_autocast(full):
    # CUDA autocast runs rms_norm in float32; CPU autocast does not, so on the CPU the
    # stream is bfloat16 before and after the weight preparation alike.
    gpu = dataclasses.replace(CPU_BF16, device="cuda")
    model = _loaded_full(full, gpu).cuda()
    features = _features(full, CPU).cuda()

    with torch.no_grad(), autocast(gpu):
        hidden = model.encode(features)

    assert hidden.dtype == torch.float32


def test_a_block_that_skipped_the_load_refuses_to_run(full):
    path, context, _ = full
    model = full_shot_model(path, context)
    features = _features(full, CPU)

    with torch.no_grad(), pytest.raises(RuntimeError, match="load_weights"):
        model(features)


def _features(full, runtime) -> torch.Tensor:
    path, context, directory = full
    decoder = MLFullShotDecoder(
        dataclasses.replace(
            full_shot_config(path, full_shot_checkpoint(path, context, directory)),
            runtime=runtime,
        ),
        context,
    )
    rng = np.random.default_rng(0)
    n_det, n_meas = context.circuit.num_detectors, context.circuit.num_measurements
    det = rng.random((64, n_det)) < 0.05
    dirty = rng.random((64, n_det)) < 0.01
    lost = rng.random((64, n_meas)) < 0.01
    return decoder._features(*upload(torch.device("cpu"), det, dirty, lost))


def _reference_block(block: TransformerBlock, x: torch.Tensor) -> torch.Tensor:
    """The block's forward from the separate projections, as trained."""
    batch_size, n_tokens, _ = x.shape
    n_heads, head_dim = block._num_heads, block._head_dim
    z = block.norm1(x)
    q = block.q_proj(z).view(batch_size, n_tokens, n_heads, head_dim)
    k = block.k_proj(z).view(batch_size, n_tokens, n_heads, head_dim)
    v = block.v_proj(z).view(batch_size, n_tokens, n_heads, head_dim)
    q, k = block.group_ropes[0](q, k)
    attn = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    )
    attn = block.out_proj(
        attn.transpose(1, 2).reshape(batch_size, n_tokens, block._attn_dim)
    )
    if block._gated_attn:
        attn = torch.sigmoid(block.gate_proj(z)) * attn
    x = x + attn
    return x + block.ffn(block.norm2(x))


def _reference_swiglu(ffn: SwiGLUFFN, x: torch.Tensor) -> torch.Tensor:
    return ffn.w2(F.silu(ffn.w1(x)) * ffn.w3(x))


@pytest.mark.parametrize("runtime", [CPU, CPU_BF16], ids=["float32", "bf16"])
@pytest.mark.parametrize("settings", [TINY, PLAIN], ids=["swiglu_gated", "plain"])
def test_the_fused_decode_equals_the_separate_projections(
    full, runtime, settings, monkeypatch
):
    model = _loaded_full(full, runtime, settings)
    features = _features(full, runtime)
    with torch.no_grad(), autocast(runtime):
        fused = model(features)
        monkeypatch.setattr(TransformerBlock, "forward", _reference_block)
        monkeypatch.setattr(SwiGLUFFN, "forward", _reference_swiglu)
        reference = model(features)

    assert fused.dtype == reference.dtype
    assert torch.equal(fused, reference)
