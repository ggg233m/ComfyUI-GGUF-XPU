import logging

import gguf
import numpy as np
import pytest
import torch

import dequant
import loader


# IQ quants are only reachable through the torch kernels once they are registered,
# and the gguf package is the reference implementation for all of them.
IQ_CASES = ("IQ1_S", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S")
K_CASES = ("Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K")
# Byte ranges holding the fp16 scales each block type multiplies by.
SCALE_BLOCKS = {
    "Q2_K": ((80, 82), (82, 84)),
    "Q3_K": ((-2, None),),
    "Q4_K": ((0, 2), (2, 4)),
    "Q5_K": ((0, 2), (2, 4)),
    "Q6_K": ((-2, None),),
}


def _fp16_bytes(values):
    return np.asarray(values, dtype=np.float16).view(np.uint8).reshape(-1, 2)


def _blocks(qtype, *, count=6, seed=20261207):
    block_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
    rng = np.random.default_rng(seed)
    blocks = rng.integers(0, 256, size=(count, type_size), dtype=np.uint8)
    # The fp16 scale fields must be finite or both sides just return NaN.
    blocks[:, 0:2] = _fp16_bytes(rng.uniform(0.005, 0.4, count))
    for start, stop in SCALE_BLOCKS.get(qtype.name, ()):
        field = slice(start, stop) if start >= 0 else slice(type_size + start, type_size)
        blocks[:, field] = _fp16_bytes(rng.uniform(0.005, 0.4, count))
    return blocks, block_size, type_size


def _bf16_bytes(values):
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    return (bits >> 16).astype(np.uint16).view(np.uint8)


def _reference(blocks, qtype):
    return gguf.quants.dequantize(blocks, qtype).astype(np.float32).reshape(blocks.shape[0], -1)

@pytest.mark.parametrize("name", IQ_CASES)
def test_iq_quants_match_gguf_reference(name):
    qtype = getattr(gguf.GGMLQuantizationType, name)
    blocks, block_size, type_size = _blocks(qtype)
    actual = dequant.dequantize_functions[qtype](
        torch.from_numpy(blocks), block_size, type_size, torch.float32
    ).numpy()
    np.testing.assert_allclose(actual, _reference(blocks, qtype), rtol=0, atol=0)


@pytest.mark.parametrize("name", IQ_CASES)
def test_iq_sycl_rejects_a_missing_grid(name):
    # The kernel dereferences the grid unconditionally, so a missing table used to
    # read whatever the driver left at that address and return garbage instead of
    # failing. Both call sites in dequant.py must pass it.
    op = _sycl_op()
    qtype = getattr(gguf.GGMLQuantizationType, name)
    blocks, _, _ = _blocks(qtype)
    with pytest.raises(RuntimeError, match="requires a grid table"):
        op(torch.from_numpy(blocks).to("xpu"), int(qtype), torch.float32)

def test_numpy_fallback_returns_logical_shape():
    # TQ2_0 is decodable by gguf but has no torch kernel here, so it exercises the
    # generic path. It used to return a flat (n_blocks, block_size) tensor.
    qtype = gguf.GGMLQuantizationType.TQ2_0
    block_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
    assert qtype not in dequant.dequantize_functions
    blocks = torch.zeros((3, type_size), dtype=torch.uint8)

    class _Stub(torch.Tensor):
        pass

    stub = blocks.as_subclass(_Stub)
    stub.tensor_type = qtype
    stub.tensor_shape = torch.Size([3 * block_size // 2, 2])
    actual = dequant.dequantize_tensor(stub, dtype=torch.float32)
    assert tuple(actual.shape) == (3 * block_size // 2, 2)

def _deepstack_sd(taps):
    return {
        f"v.deepstack.{tap}.{suffix}.weight": None
        for tap in taps
        for suffix in ("norm", "fc1", "fc2")
    }


def _deepstack_targets(sd):
    mapped = loader.sd_map_replace(loader.deepstack_reindex(sd, None), loader.CLIP_VISION_QWEN3_MAP)
    return sorted({k.split(".")[2] for k in mapped})


@pytest.mark.parametrize(
    "taps,declared",
    (
        ((8, 16, 24), [i in (8, 16, 24) for i in range(27)]),   # 8B / 32B towers
        ((5, 11, 17), [i in (5, 11, 17) for i in range(24)]),   # 4B / 2B towers
    ),
)
def test_deepstack_taps_are_renumbered_positionally(taps, declared):
    sd = _deepstack_sd(taps)
    mapped = loader.sd_map_replace(loader.deepstack_reindex(sd, declared), loader.CLIP_VISION_QWEN3_MAP)
    assert "visual.deepstack_merger_list.0.norm.weight" in mapped
    assert "visual.deepstack_merger_list.2.norm.weight" in mapped
    for tap in taps:
        assert f"visual.deepstack_merger_list.{tap}.norm.weight" not in mapped or tap < 3


def test_deepstack_falls_back_to_reading_order_without_metadata():
    assert _deepstack_targets(_deepstack_sd((5, 11, 17))) == ["0", "1", "2"]


def test_deepstack_leaves_positional_keys_alone():
    assert _deepstack_targets(_deepstack_sd((0, 1, 2))) == ["0", "1", "2"]


def test_deepstack_single_tap_uses_declared_order():
    # One merger tap is still renumberable: the file says which layer it belongs to.
    sd = _deepstack_sd((17,))
    declared = [i in (5, 11, 17) for i in range(24)]
    mapped = loader.sd_map_replace(loader.deepstack_reindex(sd, declared), loader.CLIP_VISION_QWEN3_MAP)
    assert "visual.deepstack_merger_list.2.norm.weight" in mapped


def test_deepstack_single_tap_without_metadata_is_positional():
    assert _deepstack_targets(_deepstack_sd((11,))) == ["0"]


def test_image_arch_list_tracks_comfy_registry():
    archs = loader._img_arch_list()
    assert "krea2" in archs
    assert {"flux", "qwen_image", "wan", "sd1", "sdxl", "sd3", "aura", "hyvid"} <= archs

# Q5_0/Q5_1/Q2_K/Q3_K gained native SYCL kernels; check they agree bit for bit
# with the torch implementations that were verified against gguf itself.
SYCL_CASES = ("Q5_0", "Q5_1", "Q2_K", "Q3_K", "BF16")


def _sycl_op():
    if not torch.xpu.is_available():
        pytest.skip("no XPU device")
    op = dequant._get_xpu_sycl_op()
    if op is None:
        pytest.skip("native SYCL dequant kernel not loaded")
    return op


@pytest.mark.parametrize("name", SYCL_CASES)
def test_sycl_kernel_matches_torch_reference(name):
    op = _sycl_op()
    qtype = getattr(gguf.GGMLQuantizationType, name)
    assert qtype in dequant._XPU_SYCL_QTYPES
    blocks, block_size, type_size = _blocks(qtype)
    blocks = torch.from_numpy(blocks)

    expected = dequant.dequantize_functions[qtype](
        blocks, block_size, type_size, torch.float32
    )
    actual = op(blocks.to("xpu"), int(qtype), torch.float32).cpu()

    assert torch.equal(actual, expected)


def test_bf16_sycl_matches_reference_at_odd_sizes():
    # BF16 reports block_size 1, so the kernel walks values rather than blocks;
    # cover lengths that do not divide the 256-value work-group stride.
    op = _sycl_op()
    qtype = gguf.GGMLQuantizationType.BF16
    _, type_size = gguf.GGML_QUANT_SIZES[qtype]
    rng = np.random.default_rng(3)
    for count in (1, 3, 31, 33, 127, 1000, 4097):
        # Real bf16 values, not random bytes: arbitrary bit patterns include
        # NaNs, and NaN payloads are not preserved by equal().
        values = rng.standard_normal(count).astype(np.float32)
        blocks = _bf16_bytes(values).reshape(count, type_size)
        expected = dequant.dequantize_functions[qtype](
            torch.from_numpy(blocks), 1, type_size, torch.float32
        )
        actual = op(torch.from_numpy(blocks).to("xpu"), int(qtype), torch.float32).cpu()
        assert torch.equal(actual, expected), count

# MXFP4/NVFP4 used to fall through to numpy, which bounces the block to the host.
FP4_CASES = ("MXFP4", "NVFP4")


@pytest.mark.parametrize("name", FP4_CASES)
def test_fp4_quants_match_gguf_reference(name):
    qtype = getattr(gguf.GGMLQuantizationType, name)
    assert qtype in dequant.dequantize_functions
    _, type_size = gguf.GGML_QUANT_SIZES[qtype]
    rng = np.random.default_rng(11)
    blocks = rng.integers(0, 256, size=(32, type_size), dtype=np.uint8)
    # Keep the shared scale bytes finite; arbitrary bytes decode to inf/NaN.
    if name == "NVFP4":
        blocks[:, :4] = rng.integers(8, 15 * 8, size=(32, 4), dtype=np.uint8)
    else:
        blocks[:, 0] = rng.integers(100, 140, size=32, dtype=np.uint8)

    expected = gguf.quants.dequantize(blocks, qtype).astype(np.float32).reshape(blocks.shape[0], -1)
    actual = dequant.dequantize_functions[qtype](
        torch.from_numpy(blocks), gguf.GGML_QUANT_SIZES[qtype][0], type_size, torch.float32
    ).numpy()

    np.testing.assert_allclose(actual, expected, rtol=0, atol=0)

# IQ quants take a grid table that is far too large for constant memory, so the
# op receives it as an argument. Compare against the torch kernels, which were
# themselves checked against gguf.
IQ_SYCL_CASES = ("IQ1_S", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S")


@pytest.mark.parametrize("name", IQ_SYCL_CASES)
def test_iq_sycl_kernel_matches_torch_reference(name):
    op = _sycl_op()
    qtype = getattr(gguf.GGMLQuantizationType, name)
    assert qtype in dequant._XPU_SYCL_QTYPES
    blocks, block_size, type_size = _blocks(qtype)
    blocks = torch.from_numpy(blocks)

    expected = dequant.dequantize_functions[qtype](
        blocks, block_size, type_size, torch.float32
    )
    grid = dequant._iq_sycl_grid(qtype, torch.device("xpu"))
    actual = op(blocks.to("xpu"), int(qtype), torch.float32, grid).cpu()

    assert torch.equal(actual, expected)

# A silent fallback to CPU is the failure mode that hides a stale or ABI-mismatched
# kernel: everything still runs, just several times slower.
def test_missing_kernel_warns_loudly(tmp_path, monkeypatch, caplog):
    bogus = tmp_path / "nope.pyd"
    bogus.write_bytes(b"not a torch extension")
    monkeypatch.setattr(dequant, "_XPU_SYCL_LIB_DG2", str(bogus))
    monkeypatch.setattr(dequant, "_XPU_SYCL_LIB_SPIR64", str(bogus))
    monkeypatch.setattr(dequant, "_XPU_SYCL_TRIED", False)
    monkeypatch.setattr(dequant, "_XPU_SYCL_OP", None)

    with caplog.at_level(logging.WARNING, logger="root"):
        assert dequant._get_xpu_sycl_op() is None

    text = caplog.text
    assert "fall back to CPU" in text
    # The underlying reason has to be visible, not buried at debug level.
    assert "nope.pyd" in text
