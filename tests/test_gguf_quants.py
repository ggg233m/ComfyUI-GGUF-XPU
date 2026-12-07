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
    "Q2_K": ((0, 2), (-2, None)),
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
def test_iq_quants_route_through_torch_kernels(name):
    qtype = getattr(gguf.GGMLQuantizationType, name)
    assert qtype in dequant.dequantize_functions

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
