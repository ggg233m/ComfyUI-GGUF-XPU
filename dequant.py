# (c) City96 || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
import logging
import os
import platform
from contextlib import nullcontext

import gguf
import numpy as np
import torch
from tqdm import tqdm

# ============================================================================
# Environment Variable Configuration
# ============================================================================
# COMFYUI_GGUF_BACKEND: Select a managed or legacy backend.
#   - "auto"    : Use Comfy Kitchen on XPU, otherwise preserve upstream routes
#   - "kitchen" : Let Comfy Kitchen select its backend
#   - "xpu"     : Force Comfy Kitchen's XPU backend
#   - "eager"   : Force Comfy Kitchen's portable PyTorch backend
#   - "triton"  : Use Triton kernels (requires triton package)
#   - "esimd" and "pytorch" remain compatibility aliases for "xpu" and "eager"
#
# COMFYUI_GGUF_DEBUG: Enable kernel selection debug logging (0/1)
# ============================================================================
_BACKEND_ALIASES = {"esimd": "xpu", "pytorch": "eager"}
_VALID_BACKENDS = {"auto", "kitchen", "xpu", "eager", "triton"}
BACKEND_ENV_RAW = os.environ.get("COMFYUI_GGUF_BACKEND", "auto").strip().lower()
BACKEND_ENV = _BACKEND_ALIASES.get(BACKEND_ENV_RAW, BACKEND_ENV_RAW)
if BACKEND_ENV_RAW in _BACKEND_ALIASES:
    logging.warning(
        "ComfyUI-GGUF: COMFYUI_GGUF_BACKEND=%s is deprecated; use %s",
        BACKEND_ENV_RAW,
        BACKEND_ENV,
    )
if BACKEND_ENV not in _VALID_BACKENDS:
    logging.warning(
        "ComfyUI-GGUF: unknown COMFYUI_GGUF_BACKEND=%r; using auto",
        BACKEND_ENV_RAW,
    )
    BACKEND_ENV = "auto"
DEBUG_KERNEL_SELECTION = os.environ.get("COMFYUI_GGUF_DEBUG", "0") == "1"

# ============================================================================
# Triton Kernel Support
# ============================================================================
if platform.system() == "Windows":
    HAS_TRITON = False
    logging.info("ComfyUI-GGUF: Triton not supported on Windows, using PyTorch fallback")
else:
    try:
        import triton
        import triton.language as tl
        HAS_TRITON = True
        logging.info("ComfyUI-GGUF: Triton available")
    except ImportError:
        HAS_TRITON = False
        logging.info("ComfyUI-GGUF: Triton not available")

# ============================================================================
# Comfy Kitchen managed GGUF support
#
# ComfyUI-GGUF owns GGUF tensor semantics and logical shape. Comfy Kitchen owns
# backend selection, native Omni dispatch, failure quarantine and eager fallback.
# ============================================================================
comfy_kitchen = None
_KITCHEN_IMPORT_ERROR = None
try:
    import comfy_kitchen as _comfy_kitchen

    comfy_kitchen = _comfy_kitchen
    HAS_KITCHEN = all(
        hasattr(comfy_kitchen, name)
        for name in ("dequantize_gguf", "get_gguf_route_diagnostics", "use_backend")
    )
    if not HAS_KITCHEN:
        _KITCHEN_IMPORT_ERROR = "installed package does not expose the GGUF API"
except Exception as exc:
    HAS_KITCHEN = False
    _KITCHEN_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

if HAS_KITCHEN:
    logging.info("ComfyUI-GGUF: Comfy Kitchen GGUF routing available")
else:
    logging.info("ComfyUI-GGUF: Comfy Kitchen GGUF routing unavailable (%s)", _KITCHEN_IMPORT_ERROR)

_KITCHEN_QUANT_NAMES = frozenset()
if HAS_KITCHEN:
    try:
        from comfy_kitchen.gguf import GGUF_QUANT_TYPE_TO_CODE as _KITCHEN_QUANT_CODES

        _KITCHEN_QUANT_NAMES = frozenset(_KITCHEN_QUANT_CODES)
    except (ImportError, AttributeError):
        _KITCHEN_QUANT_NAMES = frozenset({"q4_0", "q8_0", "q4_k", "q6_k"})

# ============================================================================
# Backend Selection Logic (based on environment variable)
# ============================================================================
USE_TORCH_COMPILE = False   # Disable torch.compile if using Triton

if BACKEND_ENV in {"kitchen", "xpu", "eager"}:
    USE_KITCHEN_KERNELS = HAS_KITCHEN
    USE_TRITON_KERNELS = False
    if not HAS_KITCHEN:
        logging.warning(
            "ComfyUI-GGUF: %s backend requested but Comfy Kitchen GGUF support is unavailable",
            BACKEND_ENV_RAW,
        )
elif BACKEND_ENV == "triton":
    USE_KITCHEN_KERNELS = False
    USE_TRITON_KERNELS = True
    if not HAS_TRITON:
        logging.warning("ComfyUI-GGUF: Triton backend requested but triton not available!")
else:
    USE_KITCHEN_KERNELS = HAS_KITCHEN
    USE_TRITON_KERNELS = True

# ============================================================================
# Log Current Backend Selection
# ============================================================================
def _get_active_backend():
    """Describe configured routing; completed calls are reported by Kitchen diagnostics."""
    backends = {}

    for qtype in ["Q4_0", "Q4_1", "Q8_0", "Q4_K", "Q6_K"]:
        kitchen_name = qtype.lower()
        kitchen_supported = kitchen_name in _KITCHEN_QUANT_NAMES
        if HAS_KITCHEN and USE_KITCHEN_KERNELS and kitchen_supported:
            override = BACKEND_ENV if BACKEND_ENV in {"xpu", "eager"} else "managed XPU"
            backends[qtype] = f"Kitchen ({override})"
        elif HAS_TRITON and USE_TRITON_KERNELS and qtype in ["Q4_0", "Q8_0", "Q4_1"]:
            backends[qtype] = "Triton"
        else:
            backends[qtype] = "PyTorch"
    
    return backends

_active_backends = _get_active_backend()

# Print backend selection summary
logging.info("=" * 60)
logging.info("ComfyUI-GGUF Kernel Configuration")
logging.info("=" * 60)
logging.info("  Environment: COMFYUI_GGUF_BACKEND=%s", BACKEND_ENV_RAW)
logging.info("  Available backends:")
logging.info("    - Kitchen: %s (enabled: %s)", "Yes" if HAS_KITCHEN else "No", USE_KITCHEN_KERNELS)
logging.info("    - Triton:  %s (enabled: %s)", "Yes" if HAS_TRITON else "No", USE_TRITON_KERNELS)
logging.info("    - PyTorch: Yes (fallback)")
logging.info("  Configured routes:")
for qtype, backend in _active_backends.items():
    logging.info("    - %s: %s", qtype, backend)
logging.info("=" * 60)


def get_kernel_info():
    """
    Get information about available kernels and which will be used.
    
    Returns a dict with backend availability and selection priority.
    
    Usage:
        from dequant import get_kernel_info
        info = get_kernel_info()
        print(info)
    """
    info = {
        "backends": {
            "Kitchen": {"available": HAS_KITCHEN, "enabled": USE_KITCHEN_KERNELS},
            "Triton": {"available": HAS_TRITON, "enabled": USE_TRITON_KERNELS},
            "PyTorch": {"available": True, "enabled": True},
        },
        "selection_priority": [],
        "Q4_0_kernel": None,
        "Q8_0_kernel": None,
        "Q4_K_kernel": None,
        "Q6_K_kernel": None,
        "Q4_1_kernel": None,
    }
    
    if HAS_KITCHEN and USE_KITCHEN_KERNELS:
        route = f"Kitchen ({BACKEND_ENV if BACKEND_ENV != 'auto' else 'managed'})"
        for qtype in ("Q4_0", "Q4_1", "Q8_0", "Q4_K", "Q6_K"):
            if qtype.lower() in _KITCHEN_QUANT_NAMES:
                info[f"{qtype}_kernel"] = route
        info["selection_priority"].append(
            "Comfy Kitchen (supported GGUF formats; managed XPU/eager routing)"
        )
    elif HAS_TRITON and USE_TRITON_KERNELS:
        info["Q4_0_kernel"] = "Triton"
    else:
        info["Q4_0_kernel"] = "PyTorch"
    
    # Determine Q8_0/Q4_1 kernel (Triton fallback)
    if HAS_TRITON and USE_TRITON_KERNELS:
        if info["Q8_0_kernel"] is None:
            info["Q8_0_kernel"] = "Triton"
        if info["Q4_1_kernel"] is None:
            info["Q4_1_kernel"] = "Triton"
        info["selection_priority"].append("Triton (Q8_0, Q4_1 on XPU/CUDA)")
    else:
        if info["Q8_0_kernel"] is None:
            info["Q8_0_kernel"] = "PyTorch"
        info["Q4_1_kernel"] = "PyTorch"
    
    # PyTorch fallback for K-quants if Kitchen is unavailable or disabled
    if info["Q4_K_kernel"] is None:
        info["Q4_K_kernel"] = "PyTorch"
    if info["Q6_K_kernel"] is None:
        info["Q6_K_kernel"] = "PyTorch"
    
    info["selection_priority"].append("PyTorch (fallback)")

    if HAS_KITCHEN:
        info["kitchen_diagnostics"] = comfy_kitchen.get_gguf_route_diagnostics()

    return info


# ============================================================================
# Triton Kernels for Q4_0 and Q8_0
# ============================================================================

if HAS_TRITON:
    @triton.jit
    def _dequant_q4_0_kernel(
        data_ptr,        # Input: quantized data [n_blocks * 18]
        output_ptr,      # Output: dequantized data [n_blocks * 32]
        n_elements,      # Total output elements (n_blocks * 32)
        BLOCK_SIZE: tl.constexpr,
    ):
        """
        Q4_0 Triton kernel v5 - optimized with tl.where for nibble extraction
        
        PyTorch unpacking order (via reshape and shift):
        - positions 0-15: low nibbles of bytes 0-15
        - positions 16-31: high nibbles of bytes 0-15
        
        This kernel achieves ~11x speedup over PyTorch on Intel XPU.
        """
        pid = tl.program_id(0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        
        # Calculate which Q4_0 block and position within block
        block_idx = offsets // 32
        pos_in_block = offsets % 32
        
        # Optimized byte_idx and nibble selection
        # pos 0-15: byte_idx = pos, use low nibble
        # pos 16-31: byte_idx = pos - 16, use high nibble
        byte_idx = pos_in_block & 15  # Same as % 16 but faster
        is_high = pos_in_block >> 4   # Same as // 16, gives 0 or 1
        
        # Data layout: [scale_lo, scale_hi, data0, ..., data15] per block
        data_base = block_idx * 18
        
        # Load scale (2 bytes as little-endian float16)
        scale_lo = tl.load(data_ptr + data_base, mask=mask, other=0).to(tl.uint16)
        scale_hi = tl.load(data_ptr + data_base + 1, mask=mask, other=0).to(tl.uint16)
        scale = (scale_lo | (scale_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
        
        # Load data byte and extract nibble
        data_byte = tl.load(data_ptr + data_base + 2 + byte_idx, mask=mask, other=0).to(tl.int32)
        
        # Use conditional select instead of variable shift - key optimization!
        low_nibble = data_byte & 0x0F
        high_nibble = (data_byte >> 4) & 0x0F
        nibble = tl.where(is_high == 1, high_nibble, low_nibble) - 8
        
        # Dequantize: result = scale * nibble
        result = (scale * nibble.to(tl.float32)).to(tl.float16)
        
        tl.store(output_ptr + offsets, result, mask=mask)

    @triton.jit
    def _dequant_q8_0_kernel(
        data_ptr,
        output_ptr, 
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        """
        Q8_0 Triton kernel - simpler than Q4_0 since no nibble unpacking
        """
        pid = tl.program_id(0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        
        # Calculate block and position
        block_idx = offsets // 32
        pos_in_block = offsets % 32
        
        # Data layout: [scale_lo, scale_hi, data0, ..., data31]
        data_base = block_idx * 34
        
        # Load scale
        scale_lo = tl.load(data_ptr + data_base, mask=mask, other=0).to(tl.uint16)
        scale_hi = tl.load(data_ptr + data_base + 1, mask=mask, other=0).to(tl.uint16)
        scale_bits = scale_lo | (scale_hi << 8)
        scale = scale_bits.to(tl.float16, bitcast=True).to(tl.float32)
        
        # Load int8 value (stored as uint8)
        uint8_val = tl.load(data_ptr + data_base + 2 + pos_in_block, mask=mask, other=0)
        # Convert uint8 to signed int8
        signed_val = tl.where(uint8_val > 127, uint8_val.to(tl.int32) - 256, uint8_val.to(tl.int32))
        
        # Dequantize
        result = (scale * signed_val.to(tl.float32)).to(tl.float16)
        
        tl.store(output_ptr + offsets, result, mask=mask)

    @triton.jit
    def _dequant_q4_1_kernel(
        data_ptr,
        output_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        """
        Q4_1 Triton kernel - optimized with same v5 pattern
        Format: 2 bytes scale + 2 bytes min + 16 bytes data
        Dequant: scale * nibble + min
        
        Output order matches PyTorch:
        - positions 0-15: low nibbles
        - positions 16-31: high nibbles
        """
        pid = tl.program_id(0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        
        block_idx = offsets // 32
        pos_in_block = offsets % 32
        
        # Optimized byte_idx and nibble selection
        byte_idx = pos_in_block & 15  # Same as % 16
        is_high = pos_in_block >> 4   # Same as // 16
        
        # Data layout: [scale_lo, scale_hi, min_lo, min_hi, data0, ..., data15]
        data_base = block_idx * 20  # Q4_1 is 20 bytes per block
        
        # Load scale
        scale_lo = tl.load(data_ptr + data_base, mask=mask, other=0).to(tl.uint16)
        scale_hi = tl.load(data_ptr + data_base + 1, mask=mask, other=0).to(tl.uint16)
        scale = (scale_lo | (scale_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
        
        # Load min
        min_lo = tl.load(data_ptr + data_base + 2, mask=mask, other=0).to(tl.uint16)
        min_hi = tl.load(data_ptr + data_base + 3, mask=mask, other=0).to(tl.uint16)
        min_val = (min_lo | (min_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
        
        # Load data byte and extract nibble
        data_byte = tl.load(data_ptr + data_base + 4 + byte_idx, mask=mask, other=0).to(tl.int32)
        
        # Use conditional select - no offset subtraction for Q4_1
        low_nibble = data_byte & 0x0F
        high_nibble = (data_byte >> 4) & 0x0F
        nibble = tl.where(is_high == 1, high_nibble, low_nibble).to(tl.float32)
        
        # Dequantize: result = scale * nibble + min
        result = (scale * nibble + min_val).to(tl.float16)
        
        tl.store(output_ptr + offsets, result, mask=mask)


# ============================================================================
# Triton Wrapper Functions
# ============================================================================

def _dequantize_q4_0_triton(blocks, block_size, type_size, dtype=None):
    """Triton-accelerated Q4_0 dequantization"""
    n_blocks = blocks.shape[0]
    device = blocks.device
    
    data_flat = blocks.view(-1).contiguous()
    output = torch.empty(n_blocks * 32, dtype=torch.float16, device=device)
    
    n_elements = n_blocks * 32
    BLOCK_SIZE = 1024
    grid = ((n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE,)
    
    _dequant_q4_0_kernel[grid](
        data_flat, output, n_elements,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    
    result = output.view(n_blocks, 32)
    if dtype is not None and dtype != torch.float16:
        result = result.to(dtype)
    return result


def _dequantize_q8_0_triton(blocks, block_size, type_size, dtype=None):
    """Triton-accelerated Q8_0 dequantization"""
    n_blocks = blocks.shape[0]
    device = blocks.device
    
    data_flat = blocks.view(-1).contiguous()
    output = torch.empty(n_blocks * 32, dtype=torch.float16, device=device)
    
    n_elements = n_blocks * 32
    BLOCK_SIZE = 1024
    grid = ((n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE,)
    
    _dequant_q8_0_kernel[grid](
        data_flat, output, n_elements,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    
    result = output.view(n_blocks, 32)
    if dtype is not None and dtype != torch.float16:
        result = result.to(dtype)
    return result


def _dequantize_q4_1_triton(blocks, block_size, type_size, dtype=None):
    """Triton-accelerated Q4_1 dequantization"""
    n_blocks = blocks.shape[0]
    device = blocks.device
    
    data_flat = blocks.view(-1).contiguous()
    output = torch.empty(n_blocks * 32, dtype=torch.float16, device=device)
    
    n_elements = n_blocks * 32
    BLOCK_SIZE = 1024
    grid = ((n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE,)
    
    _dequant_q4_1_kernel[grid](
        data_flat, output, n_elements,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    
    result = output.view(n_blocks, 32)
    if dtype is not None and dtype != torch.float16:
        result = result.to(dtype)
    return result


# torch.compile cache (fallback when Triton not available)
_compile_cache = {}

def get_compiled_dequant(func, device_type):
    """Get or create compiled version of dequantization function"""
    cache_key = (func.__name__, device_type)
    if cache_key not in _compile_cache:
        try:
            _compile_cache[cache_key] = torch.compile(
                func, 
                mode="reduce-overhead",
                fullgraph=False,
            )
            logging.info(f"ComfyUI-GGUF: Compiled {func.__name__} for {device_type}")
        except Exception as e:
            logging.warning(f"ComfyUI-GGUF: Failed to compile {func.__name__}: {e}")
            _compile_cache[cache_key] = func
    return _compile_cache[cache_key]


# ============================================================================
# Native SYCL XPU GGUF Dequantization (DG2 / Intel Arc)
# ============================================================================
USE_XPU_SYCL_KERNELS = os.environ.get("COMFYUI_GGUF_XPU_SYCL", "1").strip().lower() not in ("0", "false", "no", "off")
_XPU_SYCL_QTYPES = frozenset({
    gguf.GGMLQuantizationType.IQ4_XS,
    gguf.GGMLQuantizationType.Q5_0,
    gguf.GGMLQuantizationType.Q5_1,
    gguf.GGMLQuantizationType.Q2_K,
    gguf.GGMLQuantizationType.Q3_K,
    gguf.GGMLQuantizationType.Q5_K,
    gguf.GGMLQuantizationType.Q4_K,
    gguf.GGMLQuantizationType.Q6_K,
    gguf.GGMLQuantizationType.Q8_0,
    gguf.GGMLQuantizationType.Q4_0,
    gguf.GGMLQuantizationType.Q4_1,
    gguf.GGMLQuantizationType.IQ4_NL,
    gguf.GGMLQuantizationType.BF16,
    gguf.GGMLQuantizationType.IQ2_XXS,
    gguf.GGMLQuantizationType.IQ2_XS,
    gguf.GGMLQuantizationType.IQ2_S,
    gguf.GGMLQuantizationType.IQ3_XXS,
    gguf.GGMLQuantizationType.IQ3_S,
    gguf.GGMLQuantizationType.IQ1_S,
})
_XPU_SYCL_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

# The IQ kernels index a packed grid table (up to 64 KiB), too large for constant
# memory, so it is uploaded once per device and passed to the op. Row width comes
# from gguf itself; each table holds eight values for IQ2/IQ1 and four for IQ3.
_IQ_SYCL_GRID_DIMS = {
    qtype: getattr(gguf.quants, qtype.name).grid_shape[1]
    for qtype in (
        gguf.GGMLQuantizationType.IQ2_XXS,
        gguf.GGMLQuantizationType.IQ2_XS,
        gguf.GGMLQuantizationType.IQ2_S,
        gguf.GGMLQuantizationType.IQ3_XXS,
        gguf.GGMLQuantizationType.IQ3_S,
        gguf.GGMLQuantizationType.IQ1_S,
    )
}
_IQ_SYCL_GRIDS = {}

def _iq_sycl_grid(qtype, device):
    per_device = _IQ_SYCL_GRIDS.setdefault(device, {})
    table = per_device.get(qtype)
    if table is None:
        source = getattr(gguf.quants, qtype.name)
        source.init_grid()
        width = _IQ_SYCL_GRID_DIMS[qtype]
        table = torch.from_numpy(np.array(source.grid, copy=True)).reshape(-1, width).to(device)
        per_device[qtype] = table
    return table
_XPU_SYCL_OP = None
_XPU_SYCL_TRIED = False
_XPU_SYCL_LOAD_ERRORS = []
_XPU_SYCL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "xpu_dequant")
# Builds of the same kernel. An AOT one starts in ~9 ms on the architecture it
# targets; on any other GPU its kernels do not match and the first call falls
# back to compiling the embedded SPIR-V, which costs the same as the portable
# build. The portable build JIT-compiles (~2.7 s once, ~9 ms with
# SYCL_CACHE_PERSISTENT) on any Intel GPU. They all register the same torch op,
# so exactly one may be loaded per process - the loader below picks one and stops.
_XPU_SYCL_LIB_DG2 = os.path.join(_XPU_SYCL_DIR, "gguf_dequant_xpu_dg2.pyd")
_XPU_SYCL_LIB_BMG = os.path.join(_XPU_SYCL_DIR, "gguf_dequant_xpu_bmg.pyd")
_XPU_SYCL_LIB_SPIR64 = os.path.join(_XPU_SYCL_DIR, "gguf_dequant_xpu_spir64.pyd")
# AOT builds are keyed by GPU IP version, not by product name: one bmg binary
# covers every Battlemage part (B580, B570, B770, ...) and one dg2 binary covers
# the whole Arc A-series. The version string matches what "ocloc ids <target>"
# reports, and torch exposes it directly on the device properties.
_XPU_AOT_TARGET_BY_IP = {
    "12.55": "dg2",  # Xe-HPG / DG2
    "20.1": "bmg",   # Xe2 / Battlemage
}
_XPU_SYCL_CPU_STREAM_MIN_ELEMS = 16 * 1024 * 1024  # Stream large CPU tensors (e.g. token_embd) via XPU


def _xpu_aot_build():
    """AOT kernel built for this GPU's IP version, or None when there is none."""
    try:
        # Follow the active device, not device 0: a machine can put integrated
        # graphics at index 0, and the op dispatches on the tensor's device.
        device = torch.xpu.current_device()
        version = str(torch.xpu.get_device_properties(device).version).strip()
    except Exception:
        return None
    # "12.55.8" -> "12.55": the patch level does not change the target.
    target = _XPU_AOT_TARGET_BY_IP.get(".".join(version.split(".")[:2]))
    if target is None:
        logging.info(
            "ComfyUI-GGUF: no AOT kernel for GPU IP version %s; using the portable build",
            version,
        )
        return None
    # Resolve the path here rather than storing it in the table, so the module
    # level constants stay the single place that knows where the builds live.
    return {
        "dg2": _XPU_SYCL_LIB_DG2,
        "bmg": _XPU_SYCL_LIB_BMG,
    }[target]


def _kernel_build_info():
    """The torch version and ABI the loaded kernel was compiled against."""
    try:
        return torch.ops.comfyui_gguf_xpu.build_info()
    except Exception:
        # Builds made before build_info existed cannot report it.
        return "unknown (kernel predates build_info)"


def _try_load_xpu_sycl(lib_path: str):
    """Load one kernel build and return its op, or None if it will not load."""
    if not os.path.isfile(lib_path):
        _XPU_SYCL_LOAD_ERRORS.append(f"{os.path.basename(lib_path)}: not built")
        return None
    try:
        torch.ops.load_library(lib_path)
    except Exception as exc:
        # A stale or foreign-architecture build must not abort startup: the other
        # variant, or the CPU path, still works. Remember why it failed so a total
        # failure can say something more useful than "no kernel loaded".
        _XPU_SYCL_LOAD_ERRORS.append(
            f"{os.path.basename(lib_path)}: {exc} (running torch {torch.__version__})"
        )
        return None
    op = getattr(getattr(torch.ops, "comfyui_gguf_xpu", None), "dequantize", None)
    if op is None:
        _XPU_SYCL_LOAD_ERRORS.append(
            f"{os.path.basename(lib_path)}: loaded but registered no dequantize op"
        )
    return op


def _get_xpu_sycl_op():
    global _XPU_SYCL_OP, _XPU_SYCL_TRIED
    if not USE_XPU_SYCL_KERNELS:
        return None
    if _XPU_SYCL_TRIED:
        return _XPU_SYCL_OP
    _XPU_SYCL_TRIED = True
    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        return None

    # Every build registers the same op, so load exactly one: prefer the AOT build
    # compiled for this GPU's IP version, then fall back to SPIR-V, which
    # JIT-compiles for whatever GPU is actually present. A build for the wrong
    # architecture still loads and registers, but its kernels never match, so the
    # first call silently JIT-compiles and costs the same as the portable build.
    del _XPU_SYCL_LOAD_ERRORS[:]
    aot = _xpu_aot_build()
    candidates = [aot, _XPU_SYCL_LIB_SPIR64] if aot else [_XPU_SYCL_LIB_SPIR64]

    for lib_path in candidates:
        op = _try_load_xpu_sycl(lib_path)
        if op is None:
            continue
        _XPU_SYCL_OP = op
        # A build that failed on the way here is the reason the user is on the
        # portable kernel, and the only clue that their AOT copy went stale.
        for line in dict.fromkeys(_XPU_SYCL_LOAD_ERRORS):
            logging.warning("ComfyUI-GGUF: fell back after %s", line)
        # Record the build the kernel came from next to the running torch, so a
        # later upgrade that breaks the load can be traced without rebuilding.
        if logging.getLogger().isEnabledFor(logging.INFO):
            logging.info(
                "ComfyUI-GGUF: loaded native SYCL GGUF dequant (%s, built for %s; running torch %s)",
                os.path.basename(lib_path),
                _kernel_build_info(),
                torch.__version__,
            )
        return _XPU_SYCL_OP

    # Nothing loaded. That is a real regression - every dequantize then runs on the
    # CPU - and the usual cause is a rebuild against a different torch ABI, which
    # only shows up as slowness unless it is said out loud.
    logging.warning(
        "ComfyUI-GGUF: no native SYCL GGUF dequant kernel loaded; dequantization "
        "will fall back to CPU and be much slower. Rebuild with "
        "xpu_dequant/build_xpu_dequant.bat if torch changed."
    )
    for line in dict.fromkeys(_XPU_SYCL_LOAD_ERRORS):
        logging.warning("ComfyUI-GGUF:   %s", line)
    _XPU_SYCL_OP = None
    return _XPU_SYCL_OP


def _dequantize_xpu_sycl(blocks, qtype, out_dtype):
    op = _get_xpu_sycl_op()
    if op is None:
        return None
    if qtype in _IQ_SYCL_GRID_DIMS:
        return op(blocks, int(qtype), out_dtype, _iq_sycl_grid(qtype, blocks.device))
    return op(blocks, int(qtype), out_dtype)


def _dequantize_cpu_via_xpu_sycl(blocks, qtype, block_size, out_dtype):
    op = _get_xpu_sycl_op()
    if op is None:
        return None
    n_blocks = blocks.shape[0]
    chunk_blocks = 65536 if block_size == 256 else 524288  # ~32 MiB output chunk on XPU
    out = torch.empty((n_blocks, block_size), dtype=out_dtype, device=blocks.device)
    for start in range(0, n_blocks, chunk_blocks):
        stop = min(start + chunk_blocks, n_blocks)
        part = blocks[start:stop].to("xpu")
        # The IQ kernels read a packed grid table; without it they index a null
        # pointer and quietly return garbage.
        if qtype in _IQ_SYCL_GRID_DIMS:
            part = op(part, int(qtype), out_dtype, _iq_sycl_grid(qtype, device=part.device))
        else:
            part = op(part, int(qtype), out_dtype)
        out[start:stop].copy_(part.to(blocks.device))
    return out


TORCH_COMPATIBLE_QTYPES = (None, gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16)

def is_torch_compatible(tensor):
    return tensor is None or getattr(tensor, "tensor_type", None) in TORCH_COMPATIBLE_QTYPES

def is_quantized(tensor):
    return not is_torch_compatible(tensor)

@torch.compiler.disable()
def dequantize_tensor(tensor, dtype=None, dequant_dtype=None):
    qtype = getattr(tensor, "tensor_type", None)
    oshape = getattr(tensor, "tensor_shape", tensor.shape)

    if qtype in TORCH_COMPATIBLE_QTYPES:
        return tensor.to(dtype)
    elif qtype in dequantize_functions:
        # Native SYCL XPU path computes in FP32 registers and stores directly to target dtype,
        # avoiding intermediate FP32 buffers and extra casts when dequant_dtype is default/target.
        if (
            USE_XPU_SYCL_KERNELS
            and qtype in _XPU_SYCL_QTYPES
            and dequant_dtype in (None, "target")
            and (dtype is None or dtype in _XPU_SYCL_DTYPES)
            and tensor.device.type == "xpu"
            and _get_xpu_sycl_op() is not None
        ):
            target_dtype = dtype if dtype is not None else torch.float32
            return dequantize(tensor.data, qtype, oshape, dtype=target_dtype)
        if (
            USE_XPU_SYCL_KERNELS
            and qtype in _XPU_SYCL_QTYPES
            and dequant_dtype in (None, "target")
            and (dtype is None or dtype in _XPU_SYCL_DTYPES)
            and tensor.device.type == "cpu"
            and tensor.numel() * 2 >= _XPU_SYCL_CPU_STREAM_MIN_ELEMS
            and _get_xpu_sycl_op() is not None
        ):
            try:
                block_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
                rows = tensor.data.reshape(-1).view(torch.uint8)
                n_blocks = rows.numel() // type_size
                blocks = rows.reshape((n_blocks, type_size))
                target_dtype = dtype if dtype is not None else torch.float32
                res = _dequantize_cpu_via_xpu_sycl(blocks, qtype, block_size, target_dtype)
                if res is not None:
                    return res.reshape(oshape)
            except Exception as exc:
                logging.debug("ComfyUI-GGUF: XPU-streamed CPU dequant fallback: %s", exc)
        dequant_dtype = dtype if dequant_dtype == "target" else dequant_dtype
        return dequantize(tensor.data, qtype, oshape, dtype=dequant_dtype).to(dtype)
    else:
        # this is incredibly slow
        tqdm.write(f"Falling back to numpy dequant for qtype: {getattr(qtype, 'name', repr(qtype))}")
        new = gguf.quants.dequantize(tensor.cpu().numpy(), qtype)
        return torch.from_numpy(new).to(tensor.device, dtype=dtype).reshape(oshape)


# ============================================================================
# Comfy Kitchen GGUF adapter
# ============================================================================
_KITCHEN_QTYPES = {
    gguf.GGMLQuantizationType.Q4_0: "q4_0",
    gguf.GGMLQuantizationType.Q8_0: "q8_0",
    gguf.GGMLQuantizationType.Q4_K: "q4_k",
    gguf.GGMLQuantizationType.Q6_K: "q6_k",
}

if "q4_1" in _KITCHEN_QUANT_NAMES:
    _KITCHEN_QTYPES[gguf.GGMLQuantizationType.Q4_1] = "q4_1"


def _use_kitchen_for(qtype, device_type, dtype=None):
    if not HAS_KITCHEN or not USE_KITCHEN_KERNELS or qtype not in _KITCHEN_QTYPES:
        return False
    if dtype not in (None, torch.float16, torch.bfloat16):
        return False
    if BACKEND_ENV == "auto":
        return device_type == "xpu"
    return BACKEND_ENV in {"kitchen", "xpu", "eager"}


def _dequantize_kitchen(blocks, qtype, block_size, dtype=None):
    """Dequantize a plugin-owned GGUF tensor through Comfy Kitchen."""
    output_dtype = dtype if dtype is not None else torch.float16
    backend_override = BACKEND_ENV if BACKEND_ENV in {"xpu", "eager"} else None
    backend_context = (
        comfy_kitchen.use_backend(backend_override)
        if backend_override is not None
        else nullcontext()
    )
    with backend_context:
        output = comfy_kitchen.dequantize_gguf(
            blocks.reshape(-1).contiguous(),
            _KITCHEN_QTYPES[qtype],
            output_dtype=output_dtype,
            layout="comfyui",
        )
    return output.reshape(blocks.shape[0], block_size)


def _dequant_row_chunk(n_blocks, block_size, dtype, device_type):
    """Rows per dequantize slice, chosen so one slice stays ~32 MiB."""
    if n_blocks <= 1:
        return n_blocks
    elem = 4 if dtype in (None, torch.float32) else 2
    per_row = max(1, block_size * elem)
    target = 32 * 1024 * 1024
    rows = max(1, target // per_row)
    if device_type not in ('xpu', 'cuda'):
        return n_blocks
    try:
        free, _total = torch.xpu.mem_get_info() if device_type == 'xpu' else (torch.cuda.mem_get_info())
        budget = max(int(free * 0.10), 8 * 1024 * 1024)
        rows = min(rows, max(1, budget // per_row))
    except Exception:
        pass
    return max(1, min(rows, n_blocks))


def dequantize(data, qtype, oshape, dtype=None):
    """
    Dequantize tensor back to usable shape/dtype
    
    Kernel selection priority:
    1. Native SYCL kernel (Intel XPU, COMFYUI_GGUF_XPU_SYCL=1)
    2. Comfy Kitchen (Intel XPU: Q4_0, Q4_1, Q8_0, Q4_K, Q6_K)
    3. Triton (XPU/CUDA: Q4_0, Q8_0, Q4_1)
    4. PyTorch (fallback)
    """
    block_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
    
    rows = data.reshape(
        (-1, data.shape[-1])
    ).view(torch.uint8)

    n_blocks = rows.numel() // type_size
    blocks = rows.reshape((n_blocks, type_size))
    
    # Select dequantization implementation
    device_type = data.device.type

    # Try native SYCL XPU kernel first (fastest, zero intermediate buffers)
    if (
        device_type == "xpu"
        and USE_XPU_SYCL_KERNELS
        and qtype in _XPU_SYCL_QTYPES
        and (dtype is None or dtype in _XPU_SYCL_DTYPES)
    ):
        out_dtype = dtype if dtype is not None else torch.float32
        result = _dequantize_xpu_sycl(blocks, qtype, out_dtype)
        if result is not None:
            if DEBUG_KERNEL_SELECTION:
                logging.info(
                    "ComfyUI-GGUF: Using native SYCL XPU kernel for %s (%d blocks, out=%s)",
                    qtype.name,
                    n_blocks,
                    out_dtype,
                )
            return result.reshape(oshape)

    if _use_kitchen_for(qtype, device_type, dtype):
        if DEBUG_KERNEL_SELECTION:
            logging.info(
                "ComfyUI-GGUF: Using Comfy Kitchen for %s (%d blocks)",
                qtype.name,
                n_blocks,
            )
        result = _dequantize_kitchen(blocks, qtype, block_size, dtype)
        return result.reshape(oshape)
    
    # Try Triton kernels next (best performance)
    if HAS_TRITON and USE_TRITON_KERNELS and device_type in ('xpu', 'cuda'):
        if qtype == gguf.GGMLQuantizationType.Q4_0:
            if DEBUG_KERNEL_SELECTION:
                logging.info(f"ComfyUI-GGUF: Using Triton kernel for Q4_0 ({n_blocks} blocks)")
            result = _dequantize_q4_0_triton(blocks, block_size, type_size, dtype)
            return result.reshape(oshape)
        elif qtype == gguf.GGMLQuantizationType.Q8_0:
            if DEBUG_KERNEL_SELECTION:
                logging.info(f"ComfyUI-GGUF: Using Triton kernel for Q8_0 ({n_blocks} blocks)")
            result = _dequantize_q8_0_triton(blocks, block_size, type_size, dtype)
            return result.reshape(oshape)
        elif qtype == gguf.GGMLQuantizationType.Q4_1:
            if DEBUG_KERNEL_SELECTION:
                logging.info(f"ComfyUI-GGUF: Using Triton kernel for Q4_1 ({n_blocks} blocks)")
            result = _dequantize_q4_1_triton(blocks, block_size, type_size, dtype)
            return result.reshape(oshape)
    
    # Fallback to PyTorch implementation
    if DEBUG_KERNEL_SELECTION:
        logging.info(f"ComfyUI-GGUF: Using PyTorch fallback for {qtype.name} ({n_blocks} blocks)")
    dequantize_blocks = dequantize_functions[qtype]
    
    # Optionally use torch.compile for other quantization types
    if USE_TORCH_COMPILE and device_type in ('xpu', 'cuda'):
        dequantize_blocks = get_compiled_dequant(dequantize_blocks, device_type)

    # The PyTorch fallback materialises the whole weight at once. For a 5120x25600
    # projection that is a ~1000 MiB transient on top of an already loaded text
    # encoder, and it cannot be satisfied once the card is nearly full. Walk the
    # block rows in slices instead: every dequantize_blocks_* implementation is
    # row-independent, so the result is identical and the peak drops to one slice.
    chunk_rows = _dequant_row_chunk(n_blocks, block_size, dtype, device_type)
    if chunk_rows >= n_blocks:
        blocks = dequantize_blocks(blocks, block_size, type_size, dtype)
        return blocks.reshape(oshape)

    out = torch.empty((n_blocks, block_size), dtype=dtype if dtype is not None else torch.float32, device=blocks.device)
    for start in range(0, n_blocks, chunk_rows):
        stop = min(start + chunk_rows, n_blocks)
        out[start:stop] = dequantize_blocks(blocks[start:stop], block_size, type_size, dtype)
    return out.reshape(oshape)

def to_uint32(x):
    # no uint32 :(
    x = x.view(torch.uint8).to(torch.int32)
    return (x[:, 0] | x[:, 1] << 8 | x[:, 2] << 16 | x[:, 3] << 24).unsqueeze(1)

def to_uint16(x):
    x = x.view(torch.uint8).to(torch.int32)
    return (x[:, 0] | x[:, 1] << 8).unsqueeze(1)

def split_block_dims(blocks, *args):
    n_max = blocks.shape[1]
    dims = list(args) + [n_max - sum(args)]
    return torch.split(blocks, dims, dim=1)

# Full weights #
def dequantize_blocks_BF16(blocks, block_size, type_size, dtype=None):
    return (blocks.view(torch.int16).to(torch.int32) << 16).view(torch.float32)

# Legacy Quants #
def dequantize_blocks_Q8_0(blocks, block_size, type_size, dtype=None):
    """
    Optimized Q8_0 dequantization:
    - Direct slicing instead of split_block_dims
    - Reduced intermediate tensors
    """
    # Q8_0 format: 2 bytes scale + 32 bytes data (32 x int8 values)
    d = blocks[:, :2].view(torch.float16)
    if dtype is not None:
        d = d.to(dtype)
    x = blocks[:, 2:].view(torch.int8)
    return d * x

def dequantize_blocks_Q5_1(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]

    d, m, qh, qs = split_block_dims(blocks, 2, 2, 4)
    d = d.view(torch.float16).to(dtype)
    m = m.view(torch.float16).to(dtype)
    qh = to_uint32(qh)

    qh = qh.reshape((n_blocks, 1)) >> torch.arange(32, device=d.device, dtype=torch.int32).reshape(1, 32)
    ql = qs.reshape((n_blocks, -1, 1, block_size // 2)) >> torch.tensor([0, 4], device=d.device, dtype=torch.uint8).reshape(1, 1, 2, 1)
    qh = (qh & 1).to(torch.uint8)
    ql = (ql & 0x0F).reshape((n_blocks, -1))

    qs = (ql | (qh << 4))
    return (d * qs) + m

def dequantize_blocks_Q5_0(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]

    d, qh, qs = split_block_dims(blocks, 2, 4)
    d  = d.view(torch.float16).to(dtype)
    qh = to_uint32(qh)

    qh = qh.reshape(n_blocks, 1) >> torch.arange(32, device=d.device, dtype=torch.int32).reshape(1, 32)
    ql = qs.reshape(n_blocks, -1, 1, block_size // 2) >> torch.tensor([0, 4], device=d.device, dtype=torch.uint8).reshape(1, 1, 2, 1)

    qh = (qh & 1).to(torch.uint8)
    ql = (ql & 0x0F).reshape(n_blocks, -1)

    qs = (ql | (qh << 4)).to(torch.int8) - 16
    return (d * qs)

# Pre-allocated shift tensor for Q4_0/Q4_1 optimization
_Q4_SHIFT = None

def _get_q4_shift(device):
    """Get cached shift tensor for Q4_x dequantization"""
    global _Q4_SHIFT
    if _Q4_SHIFT is None or _Q4_SHIFT.device != device:
        _Q4_SHIFT = torch.tensor([0, 4], dtype=torch.uint8, device=device)
    return _Q4_SHIFT

def dequantize_blocks_Q4_1(blocks, block_size, type_size, dtype=None):
    """
    Optimized Q4_1 dequantization:
    - Direct slicing instead of split_block_dims
    - Cached shift tensor
    - Reduced reshape operations
    """
    n_blocks = blocks.shape[0]
    device = blocks.device
    
    # Q4_1 format: 2 bytes scale + 2 bytes min + 16 bytes data
    d = blocks[:, :2].view(torch.float16)
    m = blocks[:, 2:4].view(torch.float16)
    if dtype is not None:
        d = d.to(dtype)
        m = m.to(dtype)
    
    # Get cached shift tensor
    shift = _get_q4_shift(device)
    
    qs = blocks[:, 4:].reshape(n_blocks, -1, 1, block_size // 2)
    qs = (qs >> shift.reshape(1, 1, 2, 1)) & 0x0F
    qs = qs.reshape(n_blocks, -1)

    return (d * qs) + m

def dequantize_blocks_Q4_0(blocks, block_size, type_size, dtype=None):
    """
    Optimized Q4_0 dequantization:
    - Reduced tensor allocations by caching shift tensor
    - Minimized reshape operations
    - In-place operations where possible
    """
    n_blocks = blocks.shape[0]
    device = blocks.device
    
    # Split scale (d) and quantized values (qs)
    # Q4_0 format: 2 bytes scale + 16 bytes data (32 x 4-bit values)
    d = blocks[:, :2].view(torch.float16)
    if dtype is not None:
        d = d.to(dtype)
    
    # Get cached shift tensor
    shift = _get_q4_shift(device)
    
    # Unpack 4-bit values: each byte contains 2 values (low 4 bits, high 4 bits)
    qs = blocks[:, 2:].reshape(n_blocks, -1, 1, block_size // 2)
    qs = (qs >> shift.reshape(1, 1, 2, 1)) & 0x0F
    qs = qs.reshape(n_blocks, -1).to(torch.int8) - 8
    
    return d * qs

# K Quants #
QK_K = 256
K_SCALE_SIZE = 12

def get_scale_min(scales):
    n_blocks = scales.shape[0]
    scales = scales.view(torch.uint8)
    scales = scales.reshape((n_blocks, 3, 4))

    d, m, m_d = torch.split(scales, scales.shape[-2] // 3, dim=-2)

    sc = torch.cat([d & 0x3F, (m_d & 0x0F) | ((d >> 2) & 0x30)], dim=-1)
    min = torch.cat([m & 0x3F, (m_d >> 4) | ((m >> 2) & 0x30)], dim=-1)

    return (sc.reshape((n_blocks, 8)), min.reshape((n_blocks, 8)))

def dequantize_blocks_Q6_K(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]

    ql, qh, scales, d, = split_block_dims(blocks, QK_K // 2, QK_K // 4, QK_K // 16)

    scales = scales.view(torch.int8).to(dtype)
    d = d.view(torch.float16).to(dtype)
    d = (d * scales).reshape((n_blocks, QK_K // 16, 1))

    ql = ql.reshape((n_blocks, -1, 1, 64)) >> torch.tensor([0, 4], device=d.device, dtype=torch.uint8).reshape((1, 1, 2, 1))
    ql = (ql & 0x0F).reshape((n_blocks, -1, 32))
    qh = qh.reshape((n_blocks, -1, 1, 32)) >> torch.tensor([0, 2, 4, 6], device=d.device, dtype=torch.uint8).reshape((1, 1, 4, 1))
    qh = (qh & 0x03).reshape((n_blocks, -1, 32))
    q = (ql | (qh << 4)).to(torch.int8) - 32
    q = q.reshape((n_blocks, QK_K // 16, -1))

    return (d * q).reshape((n_blocks, QK_K))

def dequantize_blocks_Q5_K(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]

    d, dmin, scales, qh, qs = split_block_dims(blocks, 2, 2, K_SCALE_SIZE, QK_K // 8)

    d = d.view(torch.float16).to(dtype)
    dmin = dmin.view(torch.float16).to(dtype)

    sc, m = get_scale_min(scales)

    d = (d * sc).reshape((n_blocks, -1, 1))
    dm = (dmin * m).reshape((n_blocks, -1, 1))

    ql = qs.reshape((n_blocks, -1, 1, 32)) >> torch.tensor([0, 4], device=d.device, dtype=torch.uint8).reshape((1, 1, 2, 1))
    qh = qh.reshape((n_blocks, -1, 1, 32)) >> torch.tensor([i for i in range(8)], device=d.device, dtype=torch.uint8).reshape((1, 1, 8, 1))
    ql = (ql & 0x0F).reshape((n_blocks, -1, 32))
    qh = (qh & 0x01).reshape((n_blocks, -1, 32))
    q = (ql | (qh << 4))

    return (d * q - dm).reshape((n_blocks, QK_K))

def dequantize_blocks_Q4_K(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]

    d, dmin, scales, qs = split_block_dims(blocks, 2, 2, K_SCALE_SIZE)
    d = d.view(torch.float16).to(dtype)
    dmin = dmin.view(torch.float16).to(dtype)

    sc, m = get_scale_min(scales)

    d = (d * sc).reshape((n_blocks, -1, 1))
    dm = (dmin * m).reshape((n_blocks, -1, 1))

    qs = qs.reshape((n_blocks, -1, 1, 32)) >> torch.tensor([0, 4], device=d.device, dtype=torch.uint8).reshape((1, 1, 2, 1))
    qs = (qs & 0x0F).reshape((n_blocks, -1, 32))

    return (d * qs - dm).reshape((n_blocks, QK_K))

def dequantize_blocks_Q3_K(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]

    hmask, qs, scales, d = split_block_dims(blocks, QK_K // 8, QK_K // 4, 12)
    d = d.view(torch.float16).to(dtype)

    lscales, hscales = scales[:, :8], scales[:, 8:]
    lscales = lscales.reshape((n_blocks, 1, 8)) >> torch.tensor([0, 4], device=d.device, dtype=torch.uint8).reshape((1, 2, 1))
    lscales = lscales.reshape((n_blocks, 16))
    hscales = hscales.reshape((n_blocks, 1, 4)) >> torch.tensor([0, 2, 4, 6], device=d.device, dtype=torch.uint8).reshape((1, 4, 1))
    hscales = hscales.reshape((n_blocks, 16))
    scales = (lscales & 0x0F) | ((hscales & 0x03) << 4)
    scales = (scales.to(torch.int8) - 32)

    dl = (d * scales).reshape((n_blocks, 16, 1))

    ql = qs.reshape((n_blocks, -1, 1, 32)) >> torch.tensor([0, 2, 4, 6], device=d.device, dtype=torch.uint8).reshape((1, 1, 4, 1))
    qh = hmask.reshape(n_blocks, -1, 1, 32) >> torch.tensor([i for i in range(8)], device=d.device, dtype=torch.uint8).reshape((1, 1, 8, 1))
    ql = ql.reshape((n_blocks, 16, QK_K // 16)) & 3
    qh = (qh.reshape((n_blocks, 16, QK_K // 16)) & 1) ^ 1
    q = (ql.to(torch.int8) - (qh << 2).to(torch.int8))

    return (dl * q).reshape((n_blocks, QK_K))

def dequantize_blocks_Q2_K(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]

    scales, qs, d, dmin = split_block_dims(blocks, QK_K // 16, QK_K // 4, 2)
    d = d.view(torch.float16).to(dtype)
    dmin = dmin.view(torch.float16).to(dtype)

    # (n_blocks, 16, 1)
    dl = (d * (scales & 0xF)).reshape((n_blocks, QK_K // 16, 1))
    ml = (dmin * (scales >> 4)).reshape((n_blocks, QK_K // 16, 1))

    shift = torch.tensor([0, 2, 4, 6], device=d.device, dtype=torch.uint8).reshape((1, 1, 4, 1))

    qs = (qs.reshape((n_blocks, -1, 1, 32)) >> shift) & 3
    qs = qs.reshape((n_blocks, QK_K // 16, 16))
    qs = dl * qs - ml

    return qs.reshape((n_blocks, -1))

# IQ quants
KVALUES = torch.tensor([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=torch.int8)

def dequantize_blocks_IQ4_NL(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]

    d, qs = split_block_dims(blocks, 2)
    d = d.view(torch.float16).to(dtype)

    qs = qs.reshape((n_blocks, -1, 1, block_size//2)) >> torch.tensor([0, 4], device=d.device, dtype=torch.uint8).reshape((1, 1, 2, 1))
    qs = (qs & 0x0F).reshape((n_blocks, -1, 1)).to(torch.int64)

    kvalues = KVALUES.to(qs.device).expand(*qs.shape[:-1], 16)
    qs = torch.gather(kvalues, dim=-1, index=qs).reshape((n_blocks, -1))
    del kvalues # should still be view, but just to be safe

    return (d * qs)

def dequantize_blocks_IQ4_XS(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]
    d, scales_h, scales_l, qs = split_block_dims(blocks, 2, 2, QK_K // 64)
    d = d.view(torch.float16).to(dtype)
    scales_h = to_uint16(scales_h)

    shift_a = torch.tensor([0, 4], device=d.device, dtype=torch.uint8).reshape((1, 1, 2))
    shift_b = torch.tensor([2 * i for i in range(QK_K // 32)], device=d.device, dtype=torch.uint8).reshape((1, -1, 1))

    scales_l = scales_l.reshape((n_blocks, -1, 1)) >> shift_a.reshape((1, 1, 2))
    scales_h = scales_h.reshape((n_blocks, -1, 1)) >> shift_b.reshape((1, -1, 1))

    scales_l = scales_l.reshape((n_blocks, -1)) & 0x0F
    scales_h = scales_h.reshape((n_blocks, -1)).to(torch.uint8) & 0x03

    scales = (scales_l | (scales_h << 4)).to(torch.int8) - 32
    dl = (d * scales.to(dtype)).reshape((n_blocks, -1, 1))

    qs = qs.reshape((n_blocks, -1, 1, 16)) >> shift_a.reshape((1, 1, 2, 1))
    qs = qs.reshape((n_blocks, -1, 32, 1)) & 0x0F

    kvalues = KVALUES.to(qs.device).expand(*qs.shape[:-1], 16)
    qs = torch.gather(kvalues, dim=-1, index=qs.to(torch.int64)).reshape((n_blocks, -1, 32))
    del kvalues # see IQ4_NL
    del shift_a
    del shift_b

    return (dl * qs).reshape((n_blocks, -1))

# IQ2 / IQ3 quants
# Each of these stores a sign index and a grid index per 32-value group; the grid
# tables and the packed sign byte come straight from gguf so they cannot drift.
_IQ_SIGNS = torch.tensor(list(gguf.quants.IQ2_XXS.ksigns), dtype=torch.uint8)
_IQ_GRIDS = {}

def _iq_grid(qtype, device, dtype):
    key = (qtype, device)
    grid = _IQ_GRIDS.get(key)
    if grid is None:
        table = getattr(gguf.quants, qtype.name)
        table.init_grid()
        grid = torch.from_numpy(np.asarray(table.grid)).reshape(-1, table.grid_shape[1]).to(device)
        _IQ_GRIDS[key] = grid
    return grid.to(dtype)

def _le8(x):
    return x.view(torch.uint8).to(torch.int32)

def _le16(x):
    x = x.view(torch.uint8).to(torch.int32)
    return x[..., 0] | (x[..., 1] << 8)

def _le32(x):
    x = x.view(torch.uint8).to(torch.int64)
    return x[..., 0] | (x[..., 1] << 8) | (x[..., 2] << 16) | (x[..., 3] << 24)

def _le_nibbles(x, shifts):
    x = x.view(torch.uint8).reshape(x.shape[0], -1, 1).to(torch.int32)
    return ((x >> torch.tensor(shifts, device=x.device, dtype=torch.int32)) & 0x0F).reshape(x.shape[0], -1)

def _iq_signs(index, device):
    # ksigns[index] is one byte holding eight +-1 signs.
    packed = _IQ_SIGNS.to(device)[index].to(torch.int32)
    bits = (packed.unsqueeze(-1) >> torch.tensor([i for i in range(8)], device=device, dtype=torch.int32)) & 1
    return 1 - 2 * bits

def _sign_byte(x, device):
    bits = (x.view(torch.uint8).reshape(x.shape[0], -1, 1).to(torch.int32) >> torch.tensor([i for i in range(8)], device=device, dtype=torch.int32)) & 1
    return 1 - 2 * bits

def dequantize_blocks_IQ2_XXS(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]

    d, qs = split_block_dims(blocks, 2)
    d = d.view(torch.float16).to(dtype)
    qs = qs.view(torch.uint8).reshape((n_blocks, QK_K // 32, 8))
    qs_lo, qs_hi = qs[..., :4], _le32(qs[..., 4:])

    db = (d * (0.5 + (qs_hi >> 28).to(dtype)) * 0.25).reshape((n_blocks, -1, 1, 1))
    shift = torch.tensor([0, 7, 14, 21], device=d.device, dtype=torch.int64)
    signs = _iq_signs((qs_hi.unsqueeze(-1) >> shift) & 0x7F, d.device)

    grid = _iq_grid(gguf.GGMLQuantizationType.IQ2_XXS, d.device, dtype)
    grid = grid[qs_lo.reshape((n_blocks, -1)).to(torch.int64)]

    return (db * grid.reshape((n_blocks, -1, 4, 8)) * signs).reshape((n_blocks, QK_K))

def dequantize_blocks_IQ3_XXS(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]

    d, qs, scales = split_block_dims(blocks, 2, QK_K // 4)
    d = d.view(torch.float16).to(dtype)
    scales = _le32(scales.view(torch.uint8).reshape((n_blocks, QK_K // 32, 4)))

    db = (d * (0.5 + (scales >> 28).to(dtype)) * 0.5).reshape((n_blocks, -1, 1, 1))
    shift = torch.tensor([0, 7, 14, 21], device=d.device, dtype=torch.int64)
    signs = _iq_signs((scales.unsqueeze(-1) >> shift) & 0x7F, d.device)

    grid = _iq_grid(gguf.GGMLQuantizationType.IQ3_XXS, d.device, dtype)
    grid = grid[qs.view(torch.uint8).to(torch.int64)]

    return (db * grid.reshape((n_blocks, -1, 4, 8)) * signs).reshape((n_blocks, QK_K))

def dequantize_blocks_IQ2_XS(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]

    d, qs, scales = split_block_dims(blocks, 2, 2 * QK_K // 8)
    d = d.view(torch.float16).to(dtype)
    qs = _le16(qs.view(torch.uint8).reshape((n_blocks, 2 * QK_K // 16, 2)))

    db = (d * (0.5 + _le_nibbles(scales, [0, 4]).to(dtype)) * 0.25).reshape((n_blocks, -1, 1, 1))
    signs = _iq_signs(qs >> 9, d.device).reshape((n_blocks, -1, 2, 8))

    grid = _iq_grid(gguf.GGMLQuantizationType.IQ2_XS, d.device, dtype)
    grid = grid[(qs & 511).to(torch.int64)]

    return (db * grid.reshape((n_blocks, -1, 2, 8)) * signs).reshape((n_blocks, QK_K))

def dequantize_blocks_IQ2_S(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]

    d, qs, signs, qh, scales = split_block_dims(blocks, 2, QK_K // 8, QK_K // 8, QK_K // 32)
    d = d.view(torch.float16).to(dtype)

    db = (d * (0.5 + _le_nibbles(scales, [0, 4]).to(dtype)) * 0.25).reshape((n_blocks, -1, 1, 1))
    signs = _sign_byte(signs, d.device).reshape((n_blocks, -1, 2, 8))
    qh = ((qh.view(torch.uint8).reshape((n_blocks, QK_K // 32, 1)).to(torch.int32) >> torch.tensor([0, 2, 4, 6], device=d.device, dtype=torch.int32)) & 0x03).reshape((n_blocks, -1))
    qs = _le8(qs) | (qh << 8)

    grid = _iq_grid(gguf.GGMLQuantizationType.IQ2_S, d.device, dtype)
    grid = grid[qs.to(torch.int64)]

    return (db * grid.reshape((n_blocks, -1, 2, 8)) * signs).reshape((n_blocks, QK_K))

def dequantize_blocks_IQ3_S(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]

    d, qs, qh, signs, scales = split_block_dims(blocks, 2, QK_K // 4, QK_K // 32, QK_K // 8)
    d = d.view(torch.float16).to(dtype)

    db = (d * (1 + 2 * _le_nibbles(scales, [0, 4]).to(dtype))).reshape((n_blocks, -1, 1, 1))
    signs = _sign_byte(signs, d.device).reshape((n_blocks, -1, 4, 8))
    qh = qh.view(torch.uint8).reshape((n_blocks, QK_K // 32, 1)).to(torch.int32)
    qh = ((qh >> torch.arange(8, device=d.device, dtype=torch.int32)).reshape((n_blocks, -1))) & 1
    qs = _le8(qs) | (qh << 8)

    grid = _iq_grid(gguf.GGMLQuantizationType.IQ3_S, d.device, dtype)
    grid = grid[qs.to(torch.int64)]

    return (db * grid.reshape((n_blocks, -1, 4, 8)) * signs).reshape((n_blocks, QK_K))

def dequantize_blocks_IQ1_S(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]

    d, qs, qh = split_block_dims(blocks, 2, QK_K // 8)
    d = d.view(torch.float16).to(dtype)
    qh = _le16(qh.view(torch.uint8).reshape((n_blocks, QK_K // 32, 2)))

    dl = (d * (2 * ((qh >> 12) & 7) + 1).to(dtype)).reshape((n_blocks, -1, 1, 1))
    delta = torch.where((qh & 0x8000) == 0, 0.125, -0.125).to(dtype).reshape((n_blocks, -1, 1, 1))
    qhl = ((qh.reshape((n_blocks, QK_K // 32, 1)) >> torch.tensor([0, 3, 6, 9], device=d.device, dtype=torch.int64)) & 7).reshape((n_blocks, -1))
    qs = qs.view(torch.uint8).to(torch.int32) | (qhl.to(torch.int32) << 8)

    grid = _iq_grid(gguf.GGMLQuantizationType.IQ1_S, d.device, dtype)
    grid = grid[qs.to(torch.int64)]

    return (dl * (grid.reshape((n_blocks, -1, 4, 8)) + delta)).reshape((n_blocks, QK_K))

# MXFP4 / NVFP4 quants
# Both are micro-scaled 4-bit formats: a block carries one or four shared
# exponent bytes plus packed E2M1 indices. The index table is the doubled E2M1
# set, matching the convention gguf uses.
_E2M1 = torch.tensor([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=torch.int8)

def _e2m1_lookup(indices, device):
    table = _E2M1.to(device)
    return table[indices.to(torch.int64)]

def dequantize_blocks_MXFP4(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]

    e, qs = split_block_dims(blocks, 1)
    # ggml_e8m0_to_fp32_half: below 2 the value is a subnormal 2^-126 scale.
    e = e.to(torch.int32)
    bits = torch.where(
        e < 2,
        torch.tensor(0x00200000, device=e.device, dtype=torch.int32) << e,
        (e - 1) << 23,
    )
    d = bits.view(torch.float32).to(dtype)

    qs = qs.reshape((n_blocks, 1, block_size // 2)) >> torch.tensor([0, 4], device=qs.device, dtype=torch.uint8).reshape((1, 2, 1))
    qs = (qs & 0x0F).reshape((n_blocks, block_size))

    return d * _e2m1_lookup(qs, qs.device).to(dtype)

def dequantize_blocks_NVFP4(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]

    # Four ue4m3 scales (bias 7), one per 16-value group, all halved.
    d_bytes, qs = split_block_dims(blocks, 4)
    e = d_bytes.view(torch.uint8).to(torch.int32)
    exp = (e >> 3) & 0x0F
    man = (e & 0x07).to(dtype)
    raw = torch.where(
        exp == 0,
        man * 2.0 ** -9,
        (1.0 + man / 8.0) * 2.0 ** (exp.to(dtype) - 7),
    )
    d = torch.where((e == 0) | (e == 0x7F), 0.0, raw * 0.5).reshape((n_blocks, 4, 1)).to(dtype)

    # Each scale covers 16 values: the low nibbles then the high nibbles.
    qs = qs.view(torch.uint8).reshape((n_blocks, 4, 8))
    lo = qs & 0x0F
    hi = qs >> 4
    idx = torch.cat([lo, hi], dim=-1)

    return (d * _e2m1_lookup(idx, qs.device).to(dtype)).reshape((n_blocks, block_size))

dequantize_functions = {
    gguf.GGMLQuantizationType.BF16: dequantize_blocks_BF16,
    gguf.GGMLQuantizationType.Q8_0: dequantize_blocks_Q8_0,
    gguf.GGMLQuantizationType.Q5_1: dequantize_blocks_Q5_1,
    gguf.GGMLQuantizationType.Q5_0: dequantize_blocks_Q5_0,
    gguf.GGMLQuantizationType.Q4_1: dequantize_blocks_Q4_1,
    gguf.GGMLQuantizationType.Q4_0: dequantize_blocks_Q4_0,
    gguf.GGMLQuantizationType.Q6_K: dequantize_blocks_Q6_K,
    gguf.GGMLQuantizationType.Q5_K: dequantize_blocks_Q5_K,
    gguf.GGMLQuantizationType.Q4_K: dequantize_blocks_Q4_K,
    gguf.GGMLQuantizationType.Q3_K: dequantize_blocks_Q3_K,
    gguf.GGMLQuantizationType.Q2_K: dequantize_blocks_Q2_K,
    gguf.GGMLQuantizationType.IQ4_NL: dequantize_blocks_IQ4_NL,
    gguf.GGMLQuantizationType.IQ4_XS: dequantize_blocks_IQ4_XS,
    gguf.GGMLQuantizationType.IQ2_XXS: dequantize_blocks_IQ2_XXS,
    gguf.GGMLQuantizationType.IQ2_XS: dequantize_blocks_IQ2_XS,
    gguf.GGMLQuantizationType.IQ2_S: dequantize_blocks_IQ2_S,
    gguf.GGMLQuantizationType.IQ3_XXS: dequantize_blocks_IQ3_XXS,
    gguf.GGMLQuantizationType.IQ3_S: dequantize_blocks_IQ3_S,
    gguf.GGMLQuantizationType.IQ1_S: dequantize_blocks_IQ1_S,
    gguf.GGMLQuantizationType.MXFP4: dequantize_blocks_MXFP4,
    gguf.GGMLQuantizationType.NVFP4: dequantize_blocks_NVFP4,
}
